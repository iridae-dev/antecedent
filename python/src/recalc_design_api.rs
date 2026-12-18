//! Checked public adapter for IV, sharp RD and linear front-door recalculation.
// SPDX-License-Identifier: MIT OR Apache-2.0
use crate::NumericColumn;
use std::collections::BTreeMap;

use antecedent::analysis::recalc_design::{
    DesignModel, DesignRequest, DesignRunError, DesignSession, consume_design_with_data,
    execute_design_with_receipt,
};
use antecedent::analysis::recalc_receipt::{
    RecalcOutcome, RecalcRequestCode, RecalcRunError, UtilitySpec,
};
use antecedent::execution::recalc::{
    RecalcCapabilities, RequestSupport, ResumeContext, RetargetSupport, StageIdentities,
};
use antecedent::io::recalc_receipt_artifact::{
    CapabilitiesWire, DeclaredStageWire, RecalcReceiptArtifact, ResumeWire, identities_from_wire,
    identities_to_wire, plan_to_wire,
};
use antecedent::prelude::ExecutionContext;
use pyo3::prelude::*;
use serde::Deserialize;

use crate::recalc_api::{
    RunPayload, artifact_invalid, bounded_context, counts_wire, invalid, parse_json,
    plan_refusal_json, refusal_json, refusal_value,
};
use crate::recalc_bounds::check_columns;
use crate::{detach_catch, py_msg};

/// The family kind the Python exporter wraps the design result under (`recalc_design.py`).
const FAMILY_KIND: &str = "analysis_result";

#[derive(Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
enum ModelWire {
    #[serde(rename = "iv")]
    Iv { instrument: String },
    #[serde(rename = "rd")]
    Rd { running_variable: String, cutoff: f64, bandwidth: f64 },
    #[serde(rename = "frontdoor")]
    Frontdoor { mediator: String },
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RequestWire {
    edges: Vec<(String, String)>,
    treatment: String,
    outcome: String,
    model: ModelWire,
    benefit_per_unit: f64,
    cost: f64,
}
fn request(
    names: Vec<String>,
    columns: &[NumericColumn<'_>],
    text: &str,
    ctx: &ExecutionContext,
) -> PyResult<DesignRequest> {
    check_columns(columns, ctx)?;
    let wire: RequestWire = parse_json(text, "design request")?;
    if names.is_empty()
        || names.len() != columns.len()
        || names.iter().enumerate().any(|(i, n)| n.trim().is_empty() || names[..i].contains(n))
    {
        return Err(invalid(
            antecedent::reason::reason_details::recalc::INVALID_DATA,
            "unique named columns required",
        ));
    }
    let position = |name: &str| -> PyResult<u32> {
        names.iter().position(|n| n == name).and_then(|i| u32::try_from(i).ok()).ok_or_else(|| {
            invalid(
                antecedent::reason::reason_details::recalc::UNKNOWN_VARIABLE,
                format!("no column named `{name}`"),
            )
        })
    };
    let model = match wire.model {
        ModelWire::Iv { instrument } => DesignModel::Iv2Sls { instrument: position(&instrument)? },
        ModelWire::Rd { running_variable, cutoff, bandwidth } => {
            DesignModel::Rd { running_variable: position(&running_variable)?, cutoff, bandwidth }
        }
        ModelWire::Frontdoor { mediator } => {
            DesignModel::Frontdoor { mediator: position(&mediator)? }
        }
    };
    let treatment = position(&wire.treatment)?;
    let outcome = position(&wire.outcome)?;
    let edges = wire
        .edges
        .iter()
        .map(|(a, b)| Ok((position(a)?, position(b)?)))
        .collect::<PyResult<Vec<_>>>()?;
    Ok(DesignRequest {
        columns: crate::named_f64_columns(names, columns)?.into(),
        edges,
        treatment,
        outcome,
        model,
        utility: UtilitySpec { benefit_per_unit: wire.benefit_per_unit, cost: wire.cost },
    })
}
fn diagnostic_number(value: f64) -> serde_json::Value {
    if value.is_finite() {
        serde_json::json!(value)
    } else if value.is_nan() {
        serde_json::json!("unavailable")
    } else if value.is_sign_positive() {
        serde_json::json!("positive_infinity")
    } else {
        serde_json::json!("negative_infinity")
    }
}
#[allow(clippy::too_many_lines)]
fn design_error(error: &DesignRunError) -> String {
    match error {
        DesignRunError::WeakInstrument { point, model_fits, diagnostics } => {
            let mut wire = refusal_value(
                antecedent::reason::reason_code!("route_not_supported"),
                "decision",
                antecedent::reason::reason_details::recalc::IV_DECISION_UNAVAILABLE,
                None,
                None,
                &error.to_string(),
                None,
            );
            wire["fields"] = serde_json::json!({"point":point,"model_fits":model_fits,"diagnostics":{
                "f_statistic":diagnostic_number(diagnostics.f_statistic),"df1":diagnostics.df1,"df2":diagnostics.df2,"partial_r2":diagnostic_number(diagnostics.partial_r2),
                "anderson_rubin":diagnostics.anderson_rubin.map(|(lower,upper,level)|serde_json::json!({"lower":diagnostic_number(lower),"upper":diagnostic_number(upper),"nominal_level":level})),
                "uncertainty_withheld":diagnostics.uncertainty_withheld,
            }});
            wire.to_string()
        }
        DesignRunError::Recalc(RecalcRunError::Refused(plan)) => plan_refusal_json(plan),
        DesignRunError::Recalc(RecalcRunError::NoLiveState(stage)) => refusal_json(
            antecedent::reason::reason_code!("score_table_unavailable"),
            &stage.label(),
            antecedent::reason::reason_details::recalc::NO_LIVE_STATE,
            Some(&stage.label()),
            None,
            &error.to_string(),
            None,
        ),
        DesignRunError::Recalc(RecalcRunError::Request(detail)) => {
            let detail = detail.as_str();
            let (code, stage) = match detail {
                antecedent::reason::reason_details::recalc::CANCELLED => {
                    (antecedent::reason::reason_code!("cancelled_no_claim"), "score_artifact")
                }
                antecedent::reason::reason_details::recalc::INVALID_DATA => {
                    (antecedent::reason::reason_code!("invalid_argument"), "data_snapshot")
                }
                antecedent::reason::reason_details::recalc::INVALID_GRAPH => {
                    (antecedent::reason::reason_code!("invalid_argument"), "graph")
                }
                antecedent::reason::reason_details::recalc::INVALID_DESIGN_ROLES
                | antecedent::reason::reason_details::recalc::INVALID_RD_WINDOW => {
                    (antecedent::reason::reason_code!("invalid_argument"), "query")
                }
                antecedent::reason::reason_details::recalc::DESIGN_NOT_CHECKED => {
                    (antecedent::reason::reason_code!("effect_not_identified"), "identification")
                }
                antecedent::reason::reason_details::recalc::DESIGN_DATA_UNAVAILABLE => {
                    (antecedent::reason::reason_code!("score_table_unavailable"), "data_snapshot")
                }
                antecedent::reason::reason_details::recalc::DESIGN_ARTIFACT_UNVERIFIED => {
                    (antecedent::reason::reason_code!("route_not_supported"), "score_artifact")
                }
                antecedent::reason::reason_details::recalc::DESIGN_ARTIFACT_MISMATCH
                | antecedent::reason::reason_details::recalc::INVALID_DESIGN_ARTIFACT
                | antecedent::reason::reason_details::recalc::DESIGN_POINT_UNAVAILABLE
                | antecedent::reason::reason_details::recalc::IV_DIAGNOSTICS_UNAVAILABLE
                | antecedent::reason::reason_details::recalc::DESIGN_EFFECT_UNAVAILABLE => {
                    (antecedent::reason::reason_code!("invalid_argument"), "score_artifact")
                }
                antecedent::reason::reason_details::recalc::MEMORY_BUDGET_EXCEEDED => {
                    (antecedent::reason::reason_code!("execution_resource_limit"), "score_artifact")
                }
                _ => (antecedent::reason::reason_code!("invalid_argument"), "score_artifact"),
            };
            refusal_json(code, stage, detail, None, None, &error.to_string(), None)
        }
        DesignRunError::Recalc(RecalcRunError::Execution(cause)) => {
            use antecedent::CausalError;
            use antecedent::estimate::EstimationError;
            use antecedent::inference::StatsError;
            let (code, detail, stage) = match cause.peeled() {
                CausalError::NotIdentified { .. } => (
                    antecedent::reason::reason_code!("effect_not_identified"),
                    antecedent::reason::reason_details::recalc::DESIGN_NOT_IDENTIFIED,
                    "identification",
                ),
                CausalError::Estimate(EstimationError::Data(_) | EstimationError::Query(_)) => (
                    antecedent::reason::reason_code!("invalid_argument"),
                    antecedent::reason::reason_details::recalc::DESIGN_MODEL_DATA_INVALID,
                    "data_snapshot",
                ),
                CausalError::Estimate(EstimationError::Stats(StatsError::RankDeficient {
                    ..
                })) => (
                    antecedent::reason::reason_code!("design_rank_deficient"),
                    antecedent::reason::reason_details::recalc::DESIGN_RANK_DEFICIENT,
                    "score_artifact",
                ),
                CausalError::Estimate(
                    EstimationError::Refused { code, .. }
                    | EstimationError::RefusedWithFields { code, .. },
                ) if *code == "cancelled_no_claim" => (
                    antecedent::reason::reason_code!("cancelled_no_claim"),
                    antecedent::reason::reason_details::recalc::CANCELLED,
                    "score_artifact",
                ),
                CausalError::Estimate(
                    EstimationError::Refused { code, .. }
                    | EstimationError::RefusedWithFields { code, .. },
                ) if *code == "invalid_argument" => (
                    antecedent::reason::reason_code!("invalid_argument"),
                    antecedent::reason::reason_details::recalc::DESIGN_MODEL_DATA_INVALID,
                    "data_snapshot",
                ),
                _ => (
                    antecedent::reason::reason_code!("route_not_supported"),
                    antecedent::reason::reason_details::recalc::DESIGN_FIT_REFUSED,
                    "score_artifact",
                ),
            };
            refusal_json(code, stage, detail, None, None, &cause.to_string(), None)
        }
        DesignRunError::Recalc(RecalcRunError::Receipt(_)) => refusal_json(
            antecedent::reason::reason_code!("invalid_argument"),
            "score_artifact",
            antecedent::reason::reason_details::recalc::DESIGN_RECEIPT_INVALID,
            None,
            None,
            &error.to_string(),
            None,
        ),
    }
}
fn payload(
    previous: &StageIdentities,
    session: &DesignSession,
    caps: &RecalcCapabilities,
    outcome: &RecalcOutcome,
) -> PyResult<RunPayload> {
    let counts = outcome
        .receipt
        .entries()
        .iter()
        .map(|e| (e.stage, counts_wire(&e.counts)))
        .collect::<BTreeMap<_, _>>();
    let artifact = RecalcReceiptArtifact::seal(previous, session.identities(), caps, &counts)
        .map_err(py_msg)?;
    if artifact.plan() != &outcome.plan {
        return Err(py_msg("design receipt differs from executed plan"));
    }
    let bytes = artifact
        .to_bytes(&format!("recalc-design-{}", &artifact.receipt_identity()[..16]))
        .map_err(py_msg)?;
    let bytes = crate::recalc_family_api::receipt_container(artifact.receipt_identity(), &bytes)?;
    let result = serde_json::json!({"plan":plan_to_wire(&outcome.plan),"receipt":artifact.meta(),"law":{"ate":outcome.law.ate,"std_error":outcome.law.std_error},"decision":{"net_benefit":outcome.decision.net_benefit,"treat":outcome.decision.treat}});
    Ok((Some(result.to_string()), Some(bytes), None))
}
type ReplayPayload =
    (Option<PyDesignSession>, Option<String>, Option<Vec<u8>>, Option<String>, Option<String>);

#[pyclass(name = "DesignSessionHandle")]
struct PyDesignSession {
    inner: DesignSession,
}
impl PyDesignSession {
    fn capabilities(&self) -> RecalcCapabilities {
        RecalcCapabilities {
            boundary: self.inner.boundary(),
            request: RequestSupport::OnGrid,
            retarget: RetargetSupport::NotDeclared,
        }
    }
}
#[pymethods]
impl PyDesignSession {
    #[new]
    fn new() -> Self {
        Self { inner: DesignSession::new() }
    }
    #[staticmethod]
    fn resume(previous_json: &str, resume_json: &str) -> PyResult<Self> {
        let previous: Vec<DeclaredStageWire> = parse_json(previous_json, "previous")?;
        let ids = identities_from_wire(&previous).map_err(|e| artifact_invalid(&e))?;
        let wire: ResumeWire = parse_json(resume_json, "resume")?;
        let context = ResumeContext {
            portable_fit: wire.portable_fit,
            portable_scores: wire.portable_scores,
            supplied_data: wire.supplied_data,
            supplied_provider: wire.supplied_provider,
            scores_snapshot_bound: wire.scores_snapshot_bound,
        };
        Ok(Self { inner: DesignSession::resume(ids, context) })
    }
    fn is_live(&self) -> bool {
        self.inner.is_live()
    }
    fn identities_json(&self) -> PyResult<String> {
        serde_json::to_string(&identities_to_wire(self.inner.identities())).map_err(py_msg)
    }
    fn capabilities_json(&self) -> PyResult<String> {
        serde_json::to_string(&CapabilitiesWire::from_capabilities(&self.capabilities()))
            .map_err(py_msg)
    }
    #[pyo3(signature=(names,columns,specification,*,seed=1,threads=None,memory_limit_bytes=None,cancel=None))]
    #[allow(clippy::too_many_arguments)]
    fn plan(
        &self,
        names: Vec<String>,
        columns: Vec<NumericColumn<'_>>,
        specification: &str,
        seed: u64,
        threads: Option<u32>,
        memory_limit_bytes: Option<crate::bridge::Limit<u64>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<String> {
        let memory_limit_bytes = memory_limit_bytes.map(crate::bridge::Limit::get);
        let ctx = bounded_context(seed, threads, memory_limit_bytes, cancel);
        let request = request(names, &columns, specification, &ctx)?;
        serde_json::to_string(&plan_to_wire(&self.inner.plan(&request, &ctx))).map_err(py_msg)
    }
    #[pyo3(signature=(names,columns,specification,*,seed=1,threads=None,memory_limit_bytes=None,cancel=None))]
    #[allow(clippy::too_many_arguments)]
    fn execute(
        &mut self,
        py: Python<'_>,
        names: Vec<String>,
        columns: Vec<NumericColumn<'_>>,
        specification: &str,
        seed: u64,
        threads: Option<u32>,
        memory_limit_bytes: Option<crate::bridge::Limit<u64>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<RunPayload> {
        let memory_limit_bytes = memory_limit_bytes.map(crate::bridge::Limit::get);
        let ctx = bounded_context(seed, threads, memory_limit_bytes, cancel);
        let request = request(names, &columns, specification, &ctx)?;
        drop(columns);
        let previous = self.inner.identities().clone();
        let caps = self.capabilities();
        let session = &mut self.inner;
        let ran = detach_catch(py, move || {
            let ran = execute_design_with_receipt(session, &request, &ctx);
            Ok(ran)
        })?;
        match ran {
            Ok(outcome) => payload(&previous, &self.inner, &caps, &outcome),
            Err(error) => Ok((None, None, Some(design_error(&error)))),
        }
    }
    #[staticmethod]
    #[pyo3(signature=(artifact,names=None,columns=None,specification=None,*,seed=1,threads=None,memory_limit_bytes=None,cancel=None))]
    #[allow(clippy::too_many_arguments)]
    fn consume(
        py: Python<'_>,
        artifact: &[u8],
        names: Option<Vec<String>>,
        columns: Option<Vec<NumericColumn<'_>>>,
        specification: Option<&str>,
        seed: u64,
        threads: Option<u32>,
        memory_limit_bytes: Option<crate::bridge::Limit<u64>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<ReplayPayload> {
        let memory_limit_bytes = memory_limit_bytes.map(crate::bridge::Limit::get);
        crate::bridge::check_declared_len(artifact.len(), "design artifact")?;
        let ctx = bounded_context(seed, threads, memory_limit_bytes, cancel);
        let request = match (names, columns.as_ref(), specification) {
            (Some(names), Some(columns), Some(text)) => Some(request(names, columns, text, &ctx)?),
            (None, None, None) => None,
            _ => {
                return Err(invalid(
                    antecedent::reason::reason_details::recalc::INVALID_DATA,
                    "complete supplied design data required",
                ));
            }
        };
        drop(columns);
        let Ok(artifact) = crate::bridge::family_input_io(artifact, FAMILY_KIND) else {
            let refused = DesignRunError::Recalc(RecalcRunError::Request(
                RecalcRequestCode::InvalidDesignArtifact,
            ));
            return Ok((None, None, None, None, Some(design_error(&refused))));
        };
        let replay = detach_catch(py, move || {
            Ok(consume_design_with_data(&artifact, request.as_ref(), &ctx))
        })?;
        match replay {
            Ok(replay) => {
                let session = Self { inner: replay.session };
                let result = payload(
                    &StageIdentities::default(),
                    &session.inner,
                    &session.capabilities(),
                    &replay.outcome,
                )?;
                let digest = antecedent::identity::to_hex(&replay.artifact_digest);
                Ok((Some(session), result.0, result.1, Some(digest), None))
            }
            Err(error) => Ok((None, None, None, None, Some(design_error(&error)))),
        }
    }
    fn export_result(&self, py: Python<'_>) -> PyResult<(Option<Vec<u8>>, Option<String>)> {
        detach_catch(py, || match self.inner.export_result() {
            Ok(bytes) => {
                Ok((Some(crate::artifact_api::unidentified_analysis_container(&bytes)?), None))
            }
            Err(error) => Ok((None, Some(design_error(&error)))),
        })
    }
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyDesignSession>()
}
