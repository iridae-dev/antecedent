//! Python bridge for checked adjusted-regression selective execution.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::NumericColumn;
use std::collections::BTreeMap;

use antecedent::analysis::categorical_treatment::LevelScale;
use antecedent::analysis::recalc_adjusted::{
    AdjustedContrast, AdjustedModel, AdjustedRequest, AdjustedSession,
    execute_adjusted_with_receipt,
};
use antecedent::analysis::recalc_receipt::{
    RecalcRequestCode, RecalcRunError, TargetWeights, UtilitySpec,
};
use antecedent::analysis::vector_treatment::VectorCovariance;
use antecedent::estimate::adjustment_resume::count_adjusted_model_fits;
use antecedent::estimate::categorical_treatment::CategoricalTreatmentSpec;
use antecedent::execution::recalc::{RecalcCapabilities, ResumeContext, RetargetSupport};
use antecedent::inference::{GlmFamily, GlmOptions};
use antecedent::io::recalc_receipt_artifact::{
    CapabilitiesWire, DeclaredStageWire, RecalcReceiptArtifact, ResumeWire, identities_from_wire,
    identities_to_wire, plan_to_wire,
};
use antecedent::prelude::{ExecutionContext, VariableId};
use pyo3::prelude::*;
use serde::Deserialize;

use crate::recalc_api::{
    RunPayload, artifact_invalid, bounded_context, counts_wire, invalid, parse_json,
    plan_refusal_json, refusal_json,
};
use crate::recalc_bounds::{bounded_prediction_rows, check_columns};
use crate::{detach_catch, py_msg};

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum ModelWire {
    Linear {
        covariance: String,
    },
    Glm {
        family: String,
        max_iter: u32,
        tolerance: f64,
    },
    Categorical {
        labels: Vec<String>,
        levels: Vec<String>,
        reference: String,
        ordered: bool,
        min_level_rows: usize,
        covariance: String,
    },
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum ContrastWire {
    Numeric { active: Vec<f64>, control: Vec<f64> },
    Categorical { from: String, to: String },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RequestWire {
    edges: Vec<(String, String)>,
    treatments: Vec<String>,
    outcome: String,
    adjustment: Vec<String>,
    model: ModelWire,
    contrast: ContrastWire,
    benefit_per_unit: f64,
    cost: f64,
    target_weights: Option<Vec<f64>>,
    target_depends_on: Vec<String>,
}

fn covariance(name: &str) -> PyResult<VectorCovariance> {
    Ok(match name {
        "model_based" => VectorCovariance::ModelBased,
        "hc0" => VectorCovariance::Hc0,
        "hc1" => VectorCovariance::Hc1,
        "hc2" => VectorCovariance::Hc2,
        "hc3" => VectorCovariance::Hc3,
        _ => {
            return Err(invalid(
                antecedent::reason::reason_details::recalc::ADJUSTED_INVALID_MODEL,
                "unknown covariance",
            ));
        }
    })
}

fn build_request(
    names: Vec<String>,
    columns: &[NumericColumn<'_>],
    specification: &str,
    ctx: &ExecutionContext,
) -> PyResult<AdjustedRequest> {
    let wire: RequestWire = parse_json(specification, "adjusted request")?;
    check_columns(columns, ctx)?;
    if names.is_empty() || names.len() != columns.len() {
        return Err(invalid(
            antecedent::reason::reason_details::recalc::INVALID_DATA,
            "one named column per name is required",
        ));
    }
    for (i, name) in names.iter().enumerate() {
        if name.trim().is_empty() || names[..i].contains(name) {
            return Err(invalid(
                antecedent::reason::reason_details::recalc::INVALID_DATA,
                "column names must be unique and nonempty",
            ));
        }
    }
    let position = |name: &str| {
        names.iter().position(|n| n == name).and_then(|p| u32::try_from(p).ok()).ok_or_else(|| {
            invalid(
                antecedent::reason::reason_details::recalc::UNKNOWN_VARIABLE,
                format!("no column named `{name}`"),
            )
        })
    };
    let edges = wire
        .edges
        .iter()
        .map(|(a, b)| Ok((position(a)?, position(b)?)))
        .collect::<PyResult<Vec<_>>>()?;
    let treatments = wire.treatments.iter().map(|n| position(n)).collect::<PyResult<Vec<_>>>()?;
    let outcome = position(&wire.outcome)?;
    let adjustment = wire.adjustment.iter().map(|n| position(n)).collect::<PyResult<Vec<_>>>()?;
    if wire.target_weights.is_none() && !wire.target_depends_on.is_empty() {
        return Err(invalid(
            antecedent::reason::reason_details::recalc::INVALID_REQUEST,
            "weight dependencies need weights",
        ));
    }
    let target = wire
        .target_weights
        .map(|weights| -> PyResult<TargetWeights> {
            Ok(TargetWeights {
                weights,
                depends_on: wire
                    .target_depends_on
                    .iter()
                    .map(|n| position(n).map(VariableId::from_raw))
                    .collect::<PyResult<Vec<_>>>()?,
            })
        })
        .transpose()?;
    let model = match wire.model {
        ModelWire::Linear { covariance: name } => {
            AdjustedModel::Linear { covariance: covariance(&name)? }
        }
        ModelWire::Glm { family, max_iter, tolerance } => {
            let family = match family.as_str() {
                "binomial_logit" => GlmFamily::BinomialLogit,
                "binomial_probit" => GlmFamily::BinomialProbit,
                "gaussian_identity" => GlmFamily::GaussianIdentity,
                "poisson_log" => GlmFamily::PoissonLog,
                "negative_binomial" => GlmFamily::NegativeBinomial,
                _ => {
                    return Err(invalid(
                        antecedent::reason::reason_details::recalc::ADJUSTED_INVALID_MODEL,
                        "unknown GLM family",
                    ));
                }
            };
            if max_iter == 0 || !tolerance.is_finite() || tolerance <= 0.0 {
                return Err(invalid(
                    antecedent::reason::reason_details::recalc::ADJUSTED_INVALID_MODEL,
                    "invalid GLM fit options",
                ));
            }
            AdjustedModel::Glm { family, options: GlmOptions::new(max_iter, tolerance) }
        }
        ModelWire::Categorical {
            labels,
            levels,
            reference,
            ordered,
            min_level_rows,
            covariance: name,
        } => AdjustedModel::Categorical {
            spec: CategoricalTreatmentSpec {
                declared_levels: levels,
                scale: if ordered { LevelScale::Ordered } else { LevelScale::Unordered },
                reference,
                min_level_rows,
                pairwise: Vec::new(),
                monotonicity: None,
                covariance: covariance(&name)?,
            },
            levels: labels,
        },
    };
    let contrast = match wire.contrast {
        ContrastWire::Numeric { active, control } => AdjustedContrast::Numeric { active, control },
        ContrastWire::Categorical { from, to } => AdjustedContrast::Categorical { from, to },
    };
    Ok(AdjustedRequest {
        columns: crate::named_f64_columns(names, columns)?.into(),
        edges,
        treatments,
        outcome,
        adjustment,
        model,
        contrast,
        target,
        utility: UtilitySpec { benefit_per_unit: wire.benefit_per_unit, cost: wire.cost },
    })
}

fn adjusted_error_refusal(error: &RecalcRunError) -> String {
    match error {
        RecalcRunError::Refused(plan) => plan_refusal_json(plan),
        RecalcRunError::Request(detail) => {
            let detail = detail.as_str();
            let (code, stage) = match detail {
                antecedent::reason::reason_details::recalc::ADJUSTMENT_NOT_IDENTIFIED => {
                    (antecedent::reason::reason_code!("effect_not_identified"), "identification")
                }
                antecedent::reason::reason_details::recalc::INVALID_GRAPH
                | antecedent::reason::reason_details::recalc::INVALID_ADJUSTMENT_SET => {
                    (antecedent::reason::reason_code!("invalid_argument"), "identification")
                }
                antecedent::reason::reason_details::recalc::CATEGORICAL_ROLE_MISMATCH => {
                    (antecedent::reason::reason_code!("invalid_argument"), "query")
                }
                antecedent::reason::reason_details::recalc::CANCELLED => {
                    (antecedent::reason::reason_code!("cancelled_no_claim"), "score_artifact")
                }
                antecedent::reason::reason_details::recalc::MEMORY_BUDGET_EXCEEDED => {
                    (antecedent::reason::reason_code!("execution_resource_limit"), "score_artifact")
                }
                antecedent::reason::reason_details::recalc::INVALID_TARGET_WEIGHTS => {
                    (antecedent::reason::reason_code!("invalid_argument"), "target_population")
                }
                antecedent::reason::reason_details::recalc::INVALID_DATA => {
                    (antecedent::reason::reason_code!("invalid_argument"), "data_snapshot")
                }
                antecedent::reason::reason_details::recalc::CONTRAST_OUT_OF_SUPPORT
                | antecedent::reason::reason_details::recalc::ADJUSTED_PREDICTION_OUT_OF_SUPPORT => {
                    (antecedent::reason::reason_code!("route_not_supported"), "treatment_grid")
                }
                antecedent::reason::reason_details::recalc::INVALID_CATEGORICAL_CONTRAST
                | antecedent::reason::reason_details::recalc::INVALID_CONTRAST
                | antecedent::reason::reason_details::recalc::INCOMPATIBLE_CONTRAST => {
                    (antecedent::reason::reason_code!("invalid_argument"), "law")
                }
                _ => (antecedent::reason::reason_code!("invalid_argument"), "score_artifact"),
            };
            refusal_json(code, stage, detail, None, None, &error.to_string(), None)
        }
        RecalcRunError::NoLiveState(stage) => refusal_json(
            antecedent::reason::reason_code!("score_table_unavailable"),
            &stage.label(),
            antecedent::reason::reason_details::recalc::NO_LIVE_STATE,
            Some(&stage.label()),
            None,
            "no retained adjusted fit",
            None,
        ),
        RecalcRunError::Execution(cause) => {
            use antecedent::CausalError;
            use antecedent::estimate::EstimationError;
            use antecedent::inference::{GlmRefusalKind, StatsError};
            let (code, detail, stage) = match cause.peeled() {
                CausalError::Estimate(EstimationError::Data(_) | EstimationError::Query(_)) => (
                    antecedent::reason::reason_code!("invalid_argument"),
                    antecedent::reason::reason_details::recalc::ADJUSTED_MODEL_DATA_INVALID,
                    "data_snapshot",
                ),
                CausalError::Estimate(
                    EstimationError::Refused { code, .. }
                    | EstimationError::RefusedWithFields { code, .. },
                ) if *code == "arm_not_populated" => (
                    antecedent::reason::reason_code!("arm_not_populated"),
                    antecedent::reason::reason_details::recalc::ADJUSTED_ARM_NOT_POPULATED,
                    "score_artifact",
                ),
                CausalError::Estimate(
                    EstimationError::Refused { code, .. }
                    | EstimationError::RefusedWithFields { code, .. },
                ) if *code == "invalid_argument" => (
                    antecedent::reason::reason_code!("invalid_argument"),
                    antecedent::reason::reason_details::recalc::ADJUSTED_MODEL_DATA_INVALID,
                    "data_snapshot",
                ),
                CausalError::Estimate(
                    EstimationError::Refused { code, .. }
                    | EstimationError::RefusedWithFields { code, .. },
                ) if *code == "design_rank_deficient" => (
                    antecedent::reason::reason_code!("design_rank_deficient"),
                    antecedent::reason::reason_details::recalc::ADJUSTED_DESIGN_RANK_DEFICIENT,
                    "score_artifact",
                ),
                CausalError::Estimate(EstimationError::Stats(StatsError::GlmRefused {
                    kind,
                    ..
                })) => (
                    antecedent::reason::reason_code!("route_not_supported"),
                    match kind {
                        GlmRefusalKind::NonConverged => {
                            antecedent::reason::reason_details::recalc::ADJUSTED_GLM_NOT_CONVERGED
                        }
                        GlmRefusalKind::Separated => {
                            antecedent::reason::reason_details::recalc::ADJUSTED_GLM_SEPARATED
                        }
                        GlmRefusalKind::BoundarySaturated => {
                            antecedent::reason::reason_details::recalc::ADJUSTED_GLM_BOUNDARY_SATURATED
                        }
                    },
                    "score_artifact",
                ),
                CausalError::Estimate(EstimationError::Stats(StatsError::RankDeficient {
                    ..
                })) => (
                    antecedent::reason::reason_code!("design_rank_deficient"),
                    antecedent::reason::reason_details::recalc::ADJUSTED_DESIGN_RANK_DEFICIENT,
                    "score_artifact",
                ),
                _ => (
                    antecedent::reason::reason_code!("route_not_supported"),
                    antecedent::reason::reason_details::recalc::ADJUSTED_FIT_REFUSED,
                    "score_artifact",
                ),
            };
            refusal_json(code, stage, detail, None, None, &cause.to_string(), None)
        }
        RecalcRunError::Receipt(_) => refusal_json(
            antecedent::reason::reason_code!("invalid_argument"),
            "score_artifact",
            antecedent::reason::reason_details::recalc::ADJUSTED_RECEIPT_INVALID,
            None,
            None,
            &error.to_string(),
            None,
        ),
    }
}

/// Native retained fit; declarations never supply executable model state.
#[pyclass(name = "AdjustedSessionHandle")]
pub struct PyAdjustedSession {
    inner: AdjustedSession,
}

impl PyAdjustedSession {
    fn capabilities(&self) -> RecalcCapabilities {
        RecalcCapabilities {
            retarget: RetargetSupport::Supported,
            request: antecedent::execution::recalc::RequestSupport::OnGrid,
            boundary: self.inner.boundary(),
        }
    }
}

#[pymethods]
impl PyAdjustedSession {
    #[new]
    fn new() -> Self {
        Self { inner: AdjustedSession::new() }
    }

    #[staticmethod]
    fn resume(previous_json: &str, resume_json: &str) -> PyResult<Self> {
        let previous: Vec<DeclaredStageWire> = parse_json(previous_json, "previous")?;
        let wire: ResumeWire = parse_json(resume_json, "resume")?;
        let previous = identities_from_wire(&previous).map_err(|e| artifact_invalid(&e))?;
        let resume = ResumeContext {
            portable_fit: wire.portable_fit,
            portable_scores: wire.portable_scores,
            supplied_data: wire.supplied_data,
            supplied_provider: wire.supplied_provider,
            scores_snapshot_bound: wire.scores_snapshot_bound,
        };
        Ok(Self { inner: AdjustedSession::resume(previous, resume) })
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

    fn prediction_columns(&self) -> Option<Vec<String>> {
        self.inner.prediction_columns().map(<[String]>::to_vec)
    }

    #[pyo3(signature=(rows,columns,*,memory_limit_bytes=None))]
    fn predict(
        &self,
        py: Python<'_>,
        rows: &Bound<'_, PyAny>,
        columns: Vec<String>,
        memory_limit_bytes: Option<crate::bridge::Limit<u64>>,
    ) -> PyResult<(Option<String>, Option<String>)> {
        let memory_limit_bytes = memory_limit_bytes.map(crate::bridge::Limit::get);
        let ctx = bounded_context(0, Some(1), memory_limit_bytes, None);
        let rows = bounded_prediction_rows(
            rows,
            antecedent::reason::reason_details::recalc::ADJUSTED_PREDICTION_SCHEMA_MISMATCH,
            &ctx,
        )?;
        if let Some(expected) = self.inner.prediction_columns()
            && expected != columns
        {
            return Ok((
                None,
                Some(refusal_json(
                    antecedent::reason::reason_code!("invalid_argument"),
                    "score_artifact",
                    antecedent::reason::reason_details::recalc::ADJUSTED_PREDICTION_SCHEMA_MISMATCH,
                    None,
                    None,
                    "prediction feature names/order differ from the retained model",
                    None,
                )),
            ));
        }
        let (result, model_fits) =
            detach_catch(py, move || Ok(count_adjusted_model_fits(|| self.inner.predict(&rows))))?;
        match result {
            Ok(values) => Ok((
                Some(serde_json::json!({"values":values,"model_fits":model_fits}).to_string()),
                None,
            )),
            Err(error) => Ok((None, Some(adjusted_error_refusal(&error)))),
        }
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
        let request = build_request(names, &columns, specification, &ctx)?;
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
        let request = match build_request(names, &columns, specification, &ctx) {
            Ok(request) => request,
            Err(error) if crate::recalc_api::is_cancelled(py, &error) => {
                let cancelled = RecalcRunError::Request(RecalcRequestCode::Cancelled);
                return Ok((None, None, Some(adjusted_error_refusal(&cancelled))));
            }
            Err(error) => return Err(error),
        };
        drop(columns);
        let previous = self.inner.identities().clone();
        let capabilities = self.capabilities();
        let planned = self.inner.plan(&request, &ctx);
        let session = &mut self.inner;
        let ran = detach_catch(py, move || {
            let ran = execute_adjusted_with_receipt(session, &request, &ctx);
            Ok(ran)
        })?;
        match ran {
            Ok(outcome) => {
                let counts: BTreeMap<_, _> = outcome
                    .receipt
                    .entries()
                    .iter()
                    .map(|e| (e.stage, counts_wire(&e.counts)))
                    .collect();
                let artifact = RecalcReceiptArtifact::seal(
                    &previous,
                    self.inner.identities(),
                    &capabilities,
                    &counts,
                )
                .map_err(py_msg)?;
                if artifact.plan() != &outcome.plan {
                    return Err(py_msg("adjusted receipt differs from executed plan"));
                }
                let bytes = artifact
                    .to_bytes(&format!("recalc-adjusted-{}", &artifact.receipt_identity()[..16]))
                    .map_err(py_msg)?;
                let bytes = crate::recalc_family_api::receipt_container(
                    artifact.receipt_identity(),
                    &bytes,
                )?;
                let result = serde_json::json!({
                    "plan":plan_to_wire(&outcome.plan),"receipt":artifact.meta(),
                    "law":{"ate":outcome.law.ate,"std_error":outcome.law.std_error},
                    "decision":{"net_benefit":outcome.decision.net_benefit,"treat":outcome.decision.treat},
                });
                Ok((Some(result.to_string()), Some(bytes), None))
            }
            Err(RecalcRunError::Refused(plan)) => Ok((None, None, Some(plan_refusal_json(&plan)))),
            Err(RecalcRunError::NoLiveState(stage)) => Ok((
                None,
                None,
                Some(refusal_json(
                    antecedent::reason::reason_code!("score_table_unavailable"),
                    &stage.label(),
                    antecedent::reason::reason_details::recalc::NO_LIVE_STATE,
                    Some(&stage.label()),
                    Some("supply raw data and refit in this process".to_owned()),
                    "no retained adjusted fit",
                    Some(&planned),
                )),
            )),
            Err(error @ (RecalcRunError::Request(_) | RecalcRunError::Execution(_))) => {
                Ok((None, None, Some(adjusted_error_refusal(&error))))
            }
            Err(RecalcRunError::Receipt(error)) => Err(py_msg(error)),
        }
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyAdjustedSession>()
}
