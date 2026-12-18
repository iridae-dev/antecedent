//! Bounded Python bridge for selective recalculation with a visible receipt.
//!
//! Rust owns the stage model, the planner, the instrumented execution of the cross-fitted
//! AIPW route, the receipt counts, the portable receipt artifact and every refusal. Python
//! declares a workflow (as per-stage own-input digests for planning, or as raw columns for a
//! run) and reads back JSON. A refusal comes back as structured JSON for the Python layer
//! to raise as its own exception type; corruption and unknown versions raise
//! `CausalSerializationError`.
#![allow(clippy::too_many_arguments)]

use crate::NumericColumn;
use std::collections::BTreeMap;

use antecedent::analysis::recalc_receipt::{
    RecalcOutcome, RecalcRequest, RecalcRequestCode, RecalcRunError, RecalcSession, TargetWeights,
    UtilitySpec, execute_with_receipt,
};
use antecedent::estimate::AipwAte;
use antecedent::execution::recalc::{
    Boundary, RecalcCapabilities, RecalcPlan, RefusalReason, ResumeContext, RetargetSupport, Stage,
    StageIdentity,
};
use antecedent::io::recalc_receipt_artifact::{
    CapabilitiesWire, CountsWire, DeclaredStageWire, RecalcReceiptArtifact,
    RecalcReceiptArtifactError, ResumeWire, identities_from_wire, identities_to_wire,
    plan_from_wire, plan_to_wire,
};
use antecedent::prelude::{ExecutionContext, VariableId};
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;

use crate::{detach_catch, py_err, py_msg, value_err, with_reason_code};

pub(crate) type RunPayload = (Option<String>, Option<Vec<u8>>, Option<String>);
type ConsumePayload = (Option<String>, Option<String>);

pub(crate) fn invalid(detail: &str, text: impl AsRef<str>) -> PyErr {
    with_reason_code(
        value_err(format!("{detail}: {}", text.as_ref())),
        antecedent::reason::reason_code!("invalid_argument"),
    )
}

/// The failure of a refused run-time request: `execution_resource_limit` for a request the memory
/// limit of the execution context does not fund, `invalid_argument` for a malformed one.
pub(crate) fn request_failure(detail: RecalcRequestCode) -> PyErr {
    if detail.reason_code() == antecedent::reason::reason_code!("execution_resource_limit") {
        memory_budget_exceeded(
            "the request needs more memory than the execution context funds; next attempt: \
             raise the memory limit or shrink the request",
        )
    } else {
        invalid(detail.as_str(), "the request is malformed")
    }
}

/// A recalculation request the memory limit of the execution context does not fund:
/// `execution_resource_limit` with `recalc.memory_budget_exceeded`.
pub(crate) fn memory_budget_exceeded(text: impl AsRef<str>) -> PyErr {
    let detail = antecedent::reason::reason_details::recalc::MEMORY_BUDGET_EXCEEDED;
    crate::with_detail(
        with_reason_code(
            crate::CausalResourceError::new_err(format!("{detail}: {}", text.as_ref())),
            antecedent::reason::reason_code!("execution_resource_limit"),
        ),
        Some(detail),
    )
}

/// The failure of a receipt artifact or declaration the binding could not accept: a byte-ceiling
/// refusal (`RecalcReceiptArtifactError::refusal` with `execution_resource_limit`) is a
/// `CausalResourceError` carrying its registered detail; anything else is an invalid declaration.
pub(crate) fn artifact_invalid(error: &RecalcReceiptArtifactError) -> PyErr {
    if let Some((code, detail, text)) = error.refusal()
        && code == antecedent::reason::reason_code!("execution_resource_limit")
    {
        return crate::resource_py_err(format!(
            "{}{code}: {detail}: {text}",
            antecedent::reason::reason_code::PREFIX
        ));
    }
    invalid(antecedent::reason::reason_details::recalc::INVALID_DECLARATION, error.to_string())
}

pub(crate) fn parse_json<T: serde::de::DeserializeOwned>(text: &str, what: &str) -> PyResult<T> {
    crate::bridge::check_declared_size_for(
        text,
        &format!("recalc {what}"),
        antecedent::reason::reason_details::recalc::MEMORY_BUDGET_EXCEEDED,
    )?;
    crate::bridge::from_str_bounded(crate::bridge::admit_text(text)?).map_err(|e| {
        invalid(
            antecedent::reason::reason_details::recalc::INVALID_DECLARATION,
            format!("{what}: {e}"),
        )
    })
}

fn refusal_body(
    code: &str,
    stage: &str,
    detail: &str,
    offending: Option<&str>,
    remedy: Option<String>,
    message: &str,
    plan: Option<&RecalcPlan>,
) -> crate::bridge::RefusalJson {
    crate::bridge::RefusalJson::new(code, stage, detail, message)
        .offending(offending)
        .remedy(remedy.as_deref())
        .field("plan", plan.map(plan_to_wire))
}

/// The family's refusal for a run the caller's token stopped before any stage ran.
pub(crate) fn cancelled_refusal(plan: Option<&RecalcPlan>) -> String {
    refusal_json(
        antecedent::reason::reason_code!("cancelled_no_claim"),
        "score_artifact",
        antecedent::reason::reason_details::recalc::CANCELLED,
        None,
        Some("run again without cancelling; the session kept its previous state".to_owned()),
        "the run was cancelled before any stage ran, so nothing was retained",
        plan,
    )
}

/// Whether `error` is the cancelled admission raised while the inputs were being funded.
pub(crate) fn is_cancelled(py: Python<'_>, error: &PyErr) -> bool {
    error.is_instance_of::<crate::CausalCancelledError>(py)
}

pub(crate) fn refusal_json(
    code: &str,
    stage: &str,
    detail: &str,
    offending: Option<&str>,
    remedy: Option<String>,
    message: &str,
    plan: Option<&RecalcPlan>,
) -> String {
    refusal_body(code, stage, detail, offending, remedy, message, plan).json()
}

/// The same refusal as [`refusal_json`], as a value, so a caller can add fields
/// without parsing the text it just built.
pub(crate) fn refusal_value(
    code: &str,
    stage: &str,
    detail: &str,
    offending: Option<&str>,
    remedy: Option<String>,
    message: &str,
    plan: Option<&RecalcPlan>,
) -> serde_json::Value {
    refusal_body(code, stage, detail, offending, remedy, message, plan).value()
}

/// The refusal a refused plan carries: its first refused stage and reason.
pub(crate) fn plan_refusal_json(plan: &RecalcPlan) -> String {
    plan_refusal_json_with(plan, "supply a compatible data snapshot")
}

/// [`plan_refusal_json`] with the remedy a missing data snapshot names, for the bindings
/// that run on a live session.
pub(crate) fn plan_refusal_json_with(plan: &RecalcPlan, data_remedy: &str) -> String {
    let Some((stage, reason)) = plan.first_refusal() else {
        return refusal_json(
            antecedent::reason::reason_code!("not_executed"),
            "",
            antecedent::reason::reason_details::recalc::REFUSED,
            None,
            None,
            "recalculation refused",
            Some(plan),
        );
    };
    let offending = match &reason {
        RefusalReason::Blocked { by } => Some(by.label()),
        _ => None,
    };
    let remedy = match &reason {
        RefusalReason::OffGrid { supported_route: Some(route) }
        | RefusalReason::Unsupported { supported_route: Some(route) } => {
            Some(format!("use the separately supported route `{route}`"))
        }
        RefusalReason::Unavailable { missing } => Some(match missing {
            antecedent::execution::recalc::MissingDependency::Fit => {
                "supply a portable fit or scores, or the data snapshot to refit".to_owned()
            }
            antecedent::execution::recalc::MissingDependency::Data => data_remedy.to_owned(),
            antecedent::execution::recalc::MissingDependency::Provider => {
                "supply a compatible provider callback".to_owned()
            }
        }),
        _ => None,
    };
    refusal_json(
        reason.reason_code(),
        &stage.label(),
        reason.detail(),
        offending.as_deref(),
        remedy,
        &format!("recalculation refused at {stage}: {reason}"),
        Some(plan),
    )
}

// -- pure planning ------------------------------------------------------------------------

/// Plan `requested` against `previous` under `capabilities` from declared own-input digests.
///
/// The three arguments are JSON: two lists of `{"stage", "own"}` and one capabilities object.
/// Nothing is run: this decides and explains.
#[pyfunction]
fn plan_recalculation(
    previous_json: &str,
    requested_json: &str,
    capabilities_json: &str,
) -> PyResult<String> {
    let previous: Vec<DeclaredStageWire> = parse_json(previous_json, "previous")?;
    let requested: Vec<DeclaredStageWire> = parse_json(requested_json, "requested")?;
    let capabilities: CapabilitiesWire = parse_json(capabilities_json, "capabilities")?;
    let plan =
        plan_from_wire(&previous, &requested, &capabilities).map_err(|e| artifact_invalid(&e))?;
    serde_json::to_string(&plan_to_wire(&plan)).map_err(py_msg)
}

/// The own-input digest (64 lowercase hex characters) of a stage declaration: `label` and
/// length-prefixed `parts`.
#[pyfunction]
fn recalc_stage_identity(label: &str, parts: Vec<Vec<u8>>) -> String {
    let refs: Vec<&[u8]> = parts.iter().map(Vec::as_slice).collect();
    StageIdentity::of(label, &refs).to_hex()
}

/// The family kind a recalc receipt is saved under.
const FAMILY_KIND: &str = "recalc_receipt_v1";

fn report_json(artifact: &RecalcReceiptArtifact) -> PyResult<String> {
    serde_json::to_string(&serde_json::json!({
        "receipt": artifact.meta(),
        "plan": plan_to_wire(artifact.plan()),
    }))
    .map_err(py_msg)
}

fn consume_refusal(error: &RecalcReceiptArtifactError) -> Option<String> {
    let (code, detail, text) = error.refusal()?;
    Some(refusal_json(code, error.stage().unwrap_or(""), detail, error.stage(), None, &text, None))
}

/// Consume a receipt artifact by recomputation: `(report json, refusal json)`.
///
/// `expected_identity` is a receipt identity the caller retained independently; a
/// consistently resealed receipt of another run is refused against it.
///
/// The byte ceiling is the caller's execution context (`execution=`): a receipt or a table inside
/// it above the ceiling is the registered `execution_resource_limit` refusal
/// (`recalc_receipt.limits_exceeded`), returned as refusal JSON like every other refusal here.
#[pyfunction]
#[pyo3(signature = (artifact, expected_identity=None))]
fn consume_recalc_receipt(
    py: Python<'_>,
    artifact: &[u8],
    expected_identity: Option<String>,
) -> PyResult<ConsumePayload> {
    // Built on the calling thread: the explicit execution policy is thread-local.
    let ctx = crate::execution_api::context(0);
    let ceiling = antecedent::io::artifact_admission::artifact_byte_ceiling(&ctx);
    detach_catch(py, move || {
        // The decode holds the encoded bytes and their declared uncompressed size against the
        // context's memory limit; a context that cannot admit them is the registered
        // `execution_resource_limit` refusal.
        let Ok(_lease) = antecedent::io::artifact_admission::admit_artifact(&ctx, artifact) else {
            let limit = RecalcReceiptArtifactError::LimitsExceeded("receipt bytes");
            return match consume_refusal(&limit) {
                Some(json) => Ok((None, Some(json))),
                None => Err(crate::serialization_err(limit.to_string())),
            };
        };
        let artifact = crate::bridge::family_input(artifact, FAMILY_KIND)?;
        match RecalcReceiptArtifact::from_bytes_within(
            &artifact,
            expected_identity.as_deref(),
            ceiling,
        ) {
            Ok(done) => Ok((Some(report_json(&done)?), None)),
            Err(error) => match consume_refusal(&error) {
                Some(json) => Ok((None, Some(json))),
                None => Err(crate::serialization_err(error.to_string())),
            },
        }
    })
}

// -- session ------------------------------------------------------------------------------

fn capabilities_wire(
    retarget: &str,
    request: &str,
    supported_route: Option<&str>,
) -> CapabilitiesWire {
    CapabilitiesWire {
        retarget: retarget.to_owned(),
        request: request.to_owned(),
        supported_route: supported_route.map(str::to_owned),
        boundary: "in_process".to_owned(),
        resume: None,
    }
}

fn retarget_of(name: &str) -> PyResult<RetargetSupport> {
    capabilities_wire(name, "on_grid", None)
        .to_capabilities()
        .map(|c| c.retarget)
        .map_err(|e| artifact_invalid(&e))
}

fn request_support_of(
    request: &str,
    supported_route: Option<&str>,
) -> PyResult<antecedent::execution::recalc::RequestSupport> {
    capabilities_wire("supported", request, supported_route)
        .to_capabilities()
        .map(|c| c.request)
        .map_err(|e| artifact_invalid(&e))
}

fn column_vec(array: &PyReadonlyArray1<'_, f64>) -> Vec<f64> {
    array.as_array().to_vec()
}

/// Validate and assemble one cross-fitted AIPW average-effect request.
fn build_request(
    names: &[String],
    columns: &[NumericColumn<'_>],
    edges: &[(String, String)],
    treatment: &str,
    outcome: &str,
    target_weights: Option<&PyReadonlyArray1<'_, f64>>,
    target_depends_on: &[String],
    benefit_per_unit: f64,
    cost: f64,
    ctx: &ExecutionContext,
) -> PyResult<RecalcRequest> {
    crate::recalc_bounds::check_columns(columns, ctx)?;
    if names.is_empty() || names.len() != columns.len() {
        return Err(invalid(
            antecedent::reason::reason_details::recalc::INVALID_DATA,
            "one named numeric column per name is required",
        ));
    }
    let position = |name: &str| -> PyResult<u32> {
        let at = names.iter().position(|n| n == name).ok_or_else(|| {
            invalid(
                antecedent::reason::reason_details::recalc::UNKNOWN_VARIABLE,
                format!("no column named `{name}`"),
            )
        })?;
        u32::try_from(at).map_err(|_| {
            invalid(antecedent::reason::reason_details::recalc::INVALID_DATA, "too many columns")
        })
    };
    for (i, name) in names.iter().enumerate() {
        if name.trim().is_empty() || names[..i].contains(name) {
            return Err(invalid(
                antecedent::reason::reason_details::recalc::INVALID_DATA,
                "column names must be unique and non-empty",
            ));
        }
    }
    let columns: Vec<(String, Vec<f64>)> =
        crate::named_f64_columns(names.iter().cloned(), columns)?;
    let rows = columns[0].1.len();
    if rows == 0 || columns.iter().any(|(_, v)| v.len() != rows || v.iter().any(|x| !x.is_finite()))
    {
        return Err(invalid(
            antecedent::reason::reason_details::recalc::INVALID_DATA,
            "columns must be finite and equally long",
        ));
    }
    let treatment = position(treatment)?;
    let outcome = position(outcome)?;
    if treatment == outcome {
        return Err(invalid(
            antecedent::reason::reason_details::recalc::INVALID_REQUEST,
            "treatment and outcome must differ",
        ));
    }
    let edges = edges
        .iter()
        .map(|(from, to)| Ok((position(from)?, position(to)?)))
        .collect::<PyResult<Vec<_>>>()?;
    let target = match target_weights {
        None => {
            if !target_depends_on.is_empty() {
                return Err(invalid(
                    antecedent::reason::reason_details::recalc::INVALID_REQUEST,
                    "target_depends_on needs target weights",
                ));
            }
            None
        }
        Some(weights) => {
            let weights = column_vec(weights);
            if weights.len() != rows || weights.iter().any(|w| !w.is_finite() || *w < 0.0) {
                return Err(invalid(
                    antecedent::reason::reason_details::recalc::INVALID_REQUEST,
                    "target weights must be finite, non-negative and one per row",
                ));
            }
            let depends_on = target_depends_on
                .iter()
                .map(|name| position(name).map(VariableId::from_raw))
                .collect::<PyResult<Vec<_>>>()?;
            Some(TargetWeights { weights, depends_on })
        }
    };
    if !benefit_per_unit.is_finite() || !cost.is_finite() {
        return Err(invalid(
            antecedent::reason::reason_details::recalc::INVALID_REQUEST,
            "utility must be finite",
        ));
    }
    Ok(RecalcRequest {
        columns: columns.into(),
        edges,
        treatment,
        outcome,
        estimator: AipwAte::new().with_bootstrap_replicates(0),
        target,
        utility: UtilitySpec { benefit_per_unit, cost },
    })
}

pub(crate) fn context(seed: u64, threads: Option<u32>) -> ExecutionContext {
    let mut ctx = ExecutionContext::production(seed, crate::resolve_user_threads(threads));
    // The caller's explicit Execution (admission, token, progress) and Ctrl-C reach the run.
    crate::apply_cancel(&mut ctx, None);
    crate::execution_api::apply(&mut ctx);
    // The route proves reuse by counted fits; no persistent cache may stand in for a fit.
    ctx.cache_policy = antecedent::execution::CachePolicy::disabled();
    ctx
}

/// [`context`] under the caller's memory budget and cancellation token.
pub(crate) fn bounded_context(
    seed: u64,
    threads: Option<u32>,
    memory: Option<u64>,
    cancel: Option<crate::PyCancellationToken>,
) -> ExecutionContext {
    let mut ctx = context(seed, threads);
    ctx.set_shared_memory_limit(memory);
    crate::apply_cancel(&mut ctx, cancel);
    ctx
}

pub(crate) fn counts_wire(
    counts: &antecedent::analysis::recalc_receipt::StageCounts,
) -> CountsWire {
    CountsWire {
        identifications: counts.identifications,
        fold_fits: counts.fold_fits,
        model_fits: counts.model_fits,
        law_summaries: counts.law_summaries,
        posterior_draws: counts.posterior_draws,
        external_invocations: counts.external_invocations,
        factor_builds: counts.factor_builds,
        program_compilations: counts.program_compilations,
        provider_bindings: counts.provider_bindings,
        factor_evaluations: counts.factor_evaluations,
        integrations: counts.integrations,
        provider_calls: counts.provider_calls,
        score_computations: counts.score_computations,
        reweights: counts.reweights,
        decisions: counts.decisions,
    }
}

/// What one detached run produced.
enum Ran {
    Done(Box<RecalcOutcome>),
    Refused(Box<RecalcPlan>),
    NoLiveState(Stage),
    Cancelled,
    Failed(PyErr),
}

/// Durable selective-recalculation handle for the cross-fitted AIPW average effect.
#[pyclass(name = "RecalcSessionHandle")]
pub struct PyRecalcSession {
    inner: RecalcSession,
    retarget: RetargetSupport,
    request: antecedent::execution::recalc::RequestSupport,
    resume: Option<ResumeContext>,
}

impl PyRecalcSession {
    fn capabilities(&self) -> RecalcCapabilities {
        let boundary = match self.resume {
            Some(resume) if !self.inner.is_live() => Boundary::FreshProcess(resume),
            _ => Boundary::InProcess,
        };
        RecalcCapabilities { retarget: self.retarget, request: self.request.clone(), boundary }
    }

    fn declare(&mut self) {
        self.inner.set_retarget_support(self.retarget);
        self.inner.set_request_support(self.request.clone());
    }
}

#[pymethods]
impl PyRecalcSession {
    /// An empty in-process session.
    #[new]
    #[pyo3(signature = (retarget="supported"))]
    fn new(retarget: &str) -> PyResult<Self> {
        let retarget = retarget_of(retarget)?;
        let mut inner = RecalcSession::new();
        inner.set_retarget_support(retarget);
        Ok(Self {
            inner,
            retarget,
            request: antecedent::execution::recalc::RequestSupport::OnGrid,
            resume: None,
        })
    }

    /// A fresh-process session that knows only the previous identities (a JSON list of
    /// `{"stage", "own"}`) and what the resume context (a JSON object) names.
    #[staticmethod]
    #[pyo3(signature = (previous_json, resume_json, retarget="supported"))]
    fn resume(previous_json: &str, resume_json: &str, retarget: &str) -> PyResult<Self> {
        let previous: Vec<DeclaredStageWire> = parse_json(previous_json, "previous")?;
        let resume: ResumeWire = parse_json(resume_json, "resume")?;
        let previous = identities_from_wire(&previous).map_err(|e| artifact_invalid(&e))?;
        let resume = ResumeContext {
            portable_fit: resume.portable_fit,
            portable_scores: resume.portable_scores,
            scores_snapshot_bound: resume.scores_snapshot_bound,
            supplied_data: resume.supplied_data,
            supplied_provider: resume.supplied_provider,
        };
        let retarget = retarget_of(retarget)?;
        let mut inner = RecalcSession::resume(previous, resume);
        inner.set_retarget_support(retarget);
        Ok(Self {
            inner,
            retarget,
            request: antecedent::execution::recalc::RequestSupport::OnGrid,
            resume: Some(resume),
        })
    }

    /// Declare the estimator's retarget support for later plans.
    fn set_retarget_support(&mut self, retarget: &str) -> PyResult<()> {
        self.retarget = retarget_of(retarget)?;
        self.declare();
        Ok(())
    }

    /// Declare whether the next request is `on_grid`, `off_grid` or `unsupported`, with the
    /// separately supported route that serves it, when one exists.
    #[pyo3(signature = (request, supported_route=None))]
    fn set_request_support(
        &mut self,
        request: &str,
        supported_route: Option<&str>,
    ) -> PyResult<()> {
        self.request = request_support_of(request, supported_route)?;
        self.declare();
        Ok(())
    }

    /// Whether the session holds a live prepared study.
    fn is_live(&self) -> bool {
        self.inner.is_live()
    }

    /// The identities of the last successful run (or the resumed ones), as JSON.
    fn identities_json(&self) -> PyResult<String> {
        serde_json::to_string(&identities_to_wire(self.inner.identities())).map_err(py_msg)
    }

    /// The capabilities the next plan is made under, as JSON.
    fn capabilities_json(&self) -> PyResult<String> {
        serde_json::to_string(&CapabilitiesWire::from_capabilities(&self.capabilities()))
            .map_err(py_msg)
    }

    /// The contrast scores `phi_1 - phi_0` of the live frozen score table, for independent
    /// checks; `None` when no study is live.
    fn score_contrast<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        let table = self.inner.score_table()?;
        let column = |arm: u32| {
            let at = table.columns.iter().position(|c| c.arm == arm && c.threshold.is_none())?;
            table.column(at).ok()
        };
        let (control, active) = (column(0)?, column(1)?);
        Some(PyArray1::from_iter(py, active.iter().zip(control).map(|(a, c)| a - c)))
    }

    /// The plan `request` would run under, without running it: JSON.
    #[pyo3(signature = (names, columns, edges, treatment, outcome, benefit_per_unit, cost, *,
        target_weights=None, target_depends_on=None, seed=1, threads=None,
        memory_limit_bytes=None, cancel=None))]
    #[allow(clippy::too_many_arguments)]
    fn plan(
        &mut self,
        names: Vec<String>,
        columns: Vec<NumericColumn<'_>>,
        edges: Vec<(String, String)>,
        treatment: &str,
        outcome: &str,
        benefit_per_unit: f64,
        cost: f64,
        target_weights: Option<PyReadonlyArray1<'_, f64>>,
        target_depends_on: Option<Vec<String>>,
        seed: u64,
        threads: Option<u32>,
        memory_limit_bytes: Option<crate::bridge::Limit<u64>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<String> {
        let memory_limit_bytes = memory_limit_bytes.map(crate::bridge::Limit::get);
        let ctx = bounded_context(seed, threads, memory_limit_bytes, cancel);
        let request = build_request(
            &names,
            &columns,
            &edges,
            treatment,
            outcome,
            target_weights.as_ref(),
            &target_depends_on.unwrap_or_default(),
            benefit_per_unit,
            cost,
            &ctx,
        )?;
        // Plan under the declared capabilities that `capabilities_json` reports.
        self.declare();
        let plan = self.inner.plan(&request, &ctx);
        serde_json::to_string(&plan_to_wire(&plan)).map_err(py_msg)
    }

    /// Plan, run only what the plan says must run, count the work and seal the receipt:
    /// `(result json, receipt artifact bytes, refusal json)`.
    #[pyo3(signature = (names, columns, edges, treatment, outcome, benefit_per_unit, cost, *,
        target_weights=None, target_depends_on=None, seed=1, threads=None,
        memory_limit_bytes=None, cancel=None))]
    #[allow(clippy::too_many_arguments)]
    fn execute(
        &mut self,
        py: Python<'_>,
        names: Vec<String>,
        columns: Vec<NumericColumn<'_>>,
        edges: Vec<(String, String)>,
        treatment: &str,
        outcome: &str,
        benefit_per_unit: f64,
        cost: f64,
        target_weights: Option<PyReadonlyArray1<'_, f64>>,
        target_depends_on: Option<Vec<String>>,
        seed: u64,
        threads: Option<u32>,
        memory_limit_bytes: Option<crate::bridge::Limit<u64>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<RunPayload> {
        let memory_limit_bytes = memory_limit_bytes.map(crate::bridge::Limit::get);
        let ctx = bounded_context(seed, threads, memory_limit_bytes, cancel);
        let request = match build_request(
            &names,
            &columns,
            &edges,
            treatment,
            outcome,
            target_weights.as_ref(),
            &target_depends_on.unwrap_or_default(),
            benefit_per_unit,
            cost,
            &ctx,
        ) {
            Ok(request) => request,
            Err(error) if is_cancelled(py, &error) => {
                return Ok((None, None, Some(cancelled_refusal(None))));
            }
            Err(error) => return Err(error),
        };
        drop(columns);
        drop(target_weights);
        self.declare();
        let capabilities = self.capabilities();
        let previous = self.inner.identities().clone();
        // The session is borrowed in place, so a panic or an interrupt keeps its live study.
        let plan_ctx = bounded_context(seed, threads, memory_limit_bytes, None);
        let session = &mut self.inner;
        let (ran, request) = detach_catch(py, move || {
            let ran = match execute_with_receipt(session, &request, &ctx) {
                Ok(outcome) => Ran::Done(Box::new(outcome)),
                Err(RecalcRunError::Refused(plan)) => Ran::Refused(plan),
                Err(RecalcRunError::NoLiveState(stage)) => Ran::NoLiveState(stage),
                Err(RecalcRunError::Request(RecalcRequestCode::Cancelled)) => Ran::Cancelled,
                Err(RecalcRunError::Request(detail)) => Ran::Failed(request_failure(detail)),
                Err(RecalcRunError::Execution(error)) => Ran::Failed(py_err(error)),
                Err(RecalcRunError::Receipt(error)) => Ran::Failed(py_msg(error)),
            };
            Ok((ran, request))
        })?;
        match ran {
            Ran::Done(outcome) => self.finish(&outcome, &previous, &capabilities),
            Ran::Refused(plan) => Ok((None, None, Some(plan_refusal_json(&plan)))),
            Ran::NoLiveState(stage) => Ok((
                None,
                None,
                Some(refusal_json(
                    antecedent::reason::reason_code!("score_table_unavailable"),
                    &stage.label(),
                    antecedent::reason::reason_details::recalc::NO_LIVE_STATE,
                    Some(&stage.label()),
                    Some(
                        "run the stage in this process, or resume with supplied data so it is \
                         recomputed instead of reused"
                            .to_owned(),
                    ),
                    &format!("no live artifact to reuse for stage {stage}"),
                    Some(&self.inner.plan(&request, &plan_ctx)),
                )),
            )),
            Ran::Cancelled => Ok((
                None,
                None,
                Some(cancelled_refusal(Some(&self.inner.plan(&request, &plan_ctx)))),
            )),
            Ran::Failed(error) => Err(error),
        }
    }
}

impl PyRecalcSession {
    fn finish(
        &self,
        outcome: &RecalcOutcome,
        previous: &antecedent::execution::recalc::StageIdentities,
        capabilities: &RecalcCapabilities,
    ) -> PyResult<RunPayload> {
        let counts: BTreeMap<Stage, CountsWire> = outcome
            .receipt
            .entries()
            .iter()
            .map(|entry| (entry.stage, counts_wire(&entry.counts)))
            .collect();
        let artifact =
            RecalcReceiptArtifact::seal(previous, self.inner.identities(), capabilities, &counts)
                .map_err(py_msg)?;
        if artifact.plan() != &outcome.plan {
            return Err(py_msg("recalc receipt plan differs from the executed plan"));
        }
        let identity = artifact.receipt_identity().to_owned();
        let bytes =
            artifact.to_bytes(&format!("recalc-receipt-{}", &identity[..16])).map_err(py_msg)?;
        let bytes =
            crate::bridge::family_output(FAMILY_KIND, &serde_json::json!(identity), &bytes)?;
        let result = serde_json::json!({
            "plan": plan_to_wire(&outcome.plan),
            "receipt": artifact.meta(),
            "law": { "ate": outcome.law.ate, "std_error": outcome.law.std_error },
            "decision": {
                "net_benefit": outcome.decision.net_benefit,
                "treat": outcome.decision.treat,
            },
        });
        Ok((Some(result.to_string()), Some(bytes), None))
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(plan_recalculation, m)?)?;
    m.add_function(wrap_pyfunction!(recalc_stage_identity, m)?)?;
    m.add_function(wrap_pyfunction!(consume_recalc_receipt, m)?)?;
    m.add_class::<PyRecalcSession>()
}
