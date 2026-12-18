//! Python bridge of the marginal sensitivity model (MSM): sharp assumption-range
//! bounds of a stratified ATE, a tipping point and the sensitivity artifact.
//!
//! Python declares the strata, the analysis settings and (for the artifact) the effect
//! coordinate and the compared actions; the bounds, the tipping bracket, the artifact and
//! every refusal are Rust's. A refusal comes back as structured JSON (`code`, `detail`,
//! `message`) for the Python layer to raise as its own typed exception. Every number is an
//! assumption range or an identified value; the sampling interval is withheld.
use crate::bridge::RefusalJson;
use crate::detach_catch;
use antecedent::analysis::msm_sensitivity::{
    ActionUtility, MsmOutcomeLaw, MsmSensitivityError, MsmSensitivityResult, MsmSensitivitySpec,
    MsmStratum, msm_sensitivity, msm_sensitivity_artifact,
};
use antecedent::io::IoError;
use antecedent::io::quantity_wire::ScientificQuantityWire;
use antecedent::reason::reason_code;
use antecedent::scientific::ScientificQuantity;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use serde::Deserialize;
use serde_json::{Value, json};

/// The kind the Python `SensitivityArtifact` exports under.
const FAMILY_KIND: &str = "sensitivity_decision_v1";

/// One stratum as `(mass, propensity, treated values, treated probabilities, control
/// values, control probabilities)`.
type StratumTuple = (f64, f64, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

fn refusal_json(code: &str, detail: &str, message: &str) -> String {
    RefusalJson::new(code, "msm_sensitivity", detail, message).json()
}

fn msm_refusal(error: &MsmSensitivityError) -> String {
    refusal_json(error.code, error.detail, &error.message)
}

fn declaration_refusal(message: &str) -> String {
    refusal_json(
        reason_code!("invalid_argument"),
        antecedent::reason::reason_details::sensitivity_decision_composition::INVALID_SURFACE,
        message,
    )
}

fn io_refusal(error: &IoError) -> String {
    match error {
        IoError::Refused { code, message } => {
            let (detail, text) = message.split_once(": ").unwrap_or((
                antecedent::reason::reason_details::sensitivity_decision_composition::WRONG_CONTRACT,
                message.as_str(),
            ));
            refusal_json(code, detail, text)
        }
        other => refusal_json(
            reason_code!("invalid_argument"),
            antecedent::reason::reason_details::sensitivity_decision_composition::INVALID_ARTIFACT,
            &other.to_string(),
        ),
    }
}

pub(crate) fn strata_of(strata: Vec<StratumTuple>) -> Vec<MsmStratum> {
    strata
        .into_iter()
        .map(|(mass, propensity, tv, tp, cv, cp)| MsmStratum {
            mass,
            propensity,
            treated: MsmOutcomeLaw { values: tv, probabilities: tp },
            control: MsmOutcomeLaw { values: cv, probabilities: cp },
        })
        .collect()
}

/// The analysis settings; an omitted grid size or tolerance is the library default.
fn spec_of(
    lambda_max: f64,
    grid_points: Option<usize>,
    decision_threshold: Option<f64>,
    tolerance: Option<f64>,
    sampling_composition: Option<String>,
) -> MsmSensitivitySpec {
    let default = MsmSensitivitySpec::new(lambda_max);
    MsmSensitivitySpec {
        lambda_max,
        grid_points: grid_points.unwrap_or(default.grid_points),
        decision_threshold,
        tolerance: tolerance.unwrap_or(default.tolerance),
        sampling_composition,
    }
}

fn result_json(result: &MsmSensitivityResult) -> Value {
    let tipping = result.tipping.as_ref().map(|tipping| {
        json!({
            "threshold": tipping.threshold,
            "direction": tipping.direction.name(),
            "status": tipping.status.name(),
            "bracketed": tipping.bracketed,
            "bracket": tipping.bracket.map(|b| json!({
                "lower": b.lower,
                "upper": b.upper,
                "iterations": b.iterations,
            })),
            "tolerance": tipping.tolerance,
        })
    });
    json!({
        "family": result.family,
        "perturbation_scale": result.perturbation_scale,
        "normalization": result.normalization,
        "target": result.target,
        "identified": result.identified,
        "lambda_max": result.lambda_max,
        "grid": result
            .grid
            .iter()
            .map(|p| json!({"lambda": p.lambda, "lower": p.lower, "upper": p.upper}))
            .collect::<Vec<_>>(),
        "decision_threshold": result.decision_threshold,
        "tipping": tipping,
        "tolerance": result.tolerance,
        "strata": result.strata,
        "method": result.method,
        "interpretation": result.interpretation,
        "inference_claim": result.inference_claim,
        "uncertainty": {
            "sampling_interval": result.uncertainty.sampling_interval,
            "reason_code": result.uncertainty.reason_code,
            "detail": result.uncertainty.detail,
        },
    })
}

/// Sharp MSM bounds of the stratified ATE over a `Lambda` grid; returns the result JSON or
/// a structured refusal.
#[pyfunction]
#[pyo3(signature = (
    strata, lambda_max, grid_points=None, decision_threshold=None, tolerance=None,
    sampling_composition=None, memory_bytes=None, cancel=None
))]
#[doc(hidden)]
fn msm_sensitivity_run(
    py: Python<'_>,
    strata: Vec<StratumTuple>,
    lambda_max: f64,
    grid_points: Option<usize>,
    decision_threshold: Option<f64>,
    tolerance: Option<f64>,
    sampling_composition: Option<String>,
    memory_bytes: Option<crate::bridge::Limit<u64>>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<(Option<String>, Option<String>)> {
    let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
    let spec =
        spec_of(lambda_max, grid_points, decision_threshold, tolerance, sampling_composition);
    let ctx = crate::transport_common::execution_context(0, memory_bytes, cancel);
    detach_catch(py, move || {
        Ok(match msm_sensitivity(&strata_of(strata), &spec, &ctx) {
            Ok(result) => (Some(result_json(&result).to_string()), None),
            Err(error) => (None, Some(msm_refusal(&error))),
        })
    })
}

use antecedent::analysis::{PreparedCalculation, msm_sensitivity as msm};

#[pyclass(frozen, module = "antecedent._native")]
struct PreparedMsm(PreparedCalculation<MsmSensitivityResult, MsmSensitivityError>);

#[pymethods]
impl PreparedMsm {
    #[pyo3(signature=(memory_bytes=None,cancel=None))]
    fn run(
        &self,
        py: Python<'_>,
        memory_bytes: Option<crate::bridge::Limit<u64>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<(Option<String>, Option<String>)> {
        let ctx = crate::transport_common::execution_context(
            0,
            memory_bytes.map(crate::bridge::Limit::get),
            cancel,
        );
        detach_catch(py, || {
            if ctx.cancellation.is_cancelled() {
                return Ok((
                    None,
                    Some(msm_refusal(&MsmSensitivityError {
                        code: "execution_cancelled",
                        detail: antecedent::reason::reason_details::msm_sensitivity::CANCELLED,
                        message: "the execution context is cancelled".to_owned(),
                    })),
                ));
            }
            Ok(match self.0.run(&ctx) {
                Ok(result) => (Some(result_json(&result).to_string()), None),
                Err(error) => (None, Some(msm_refusal(&error))),
            })
        })
    }
}
#[pyfunction]
#[pyo3(signature = (
    strata, lambda_max, grid_points=None, decision_threshold=None, tolerance=None,
    sampling_composition=None, memory_bytes=None, cancel=None
))]
#[doc(hidden)]
fn msm_prepare(
    py: Python<'_>,
    strata: Vec<StratumTuple>,
    lambda_max: f64,
    grid_points: Option<usize>,
    decision_threshold: Option<f64>,
    tolerance: Option<f64>,
    sampling_composition: Option<String>,
    memory_bytes: Option<crate::bridge::Limit<u64>>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<PreparedMsm> {
    let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
    let spec =
        spec_of(lambda_max, grid_points, decision_threshold, tolerance, sampling_composition);
    let ctx = crate::transport_common::execution_context(0, memory_bytes, cancel);
    detach_catch(py, move || {
        msm::prepare_msm_sensitivity(strata_of(strata), spec, &ctx)
            .map(PreparedMsm)
            .map_err(crate::py_err)
    })
}

#[pyclass(frozen, module = "antecedent._native")]
struct PreparedMsmPoint(PreparedCalculation<msm::MsmPoint, MsmSensitivityError>);

type MsmPointReply = (Option<(f64, f64, f64)>, Option<String>);

#[pymethods]
impl PreparedMsmPoint {
    #[pyo3(signature=(memory_bytes=None,cancel=None))]
    fn run(
        &self,
        py: Python<'_>,
        memory_bytes: Option<crate::bridge::Limit<u64>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<MsmPointReply> {
        let ctx = crate::transport_common::execution_context(
            0,
            memory_bytes.map(crate::bridge::Limit::get),
            cancel,
        );
        detach_catch(py, || {
            Ok(match self.0.run(&ctx) {
                Ok(point) => (Some((point.lambda, point.lower, point.upper)), None),
                Err(error) => (None, Some(msm_refusal(&error))),
            })
        })
    }
}

#[pyfunction]
#[pyo3(signature=(strata,lambda_value,memory_bytes=None,cancel=None))]
fn msm_prepare_point(
    py: Python<'_>,
    strata: Vec<StratumTuple>,
    lambda_value: f64,
    memory_bytes: Option<crate::bridge::Limit<u64>>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<PreparedMsmPoint> {
    let ctx = crate::transport_common::execution_context(
        0,
        memory_bytes.map(crate::bridge::Limit::get),
        cancel,
    );
    detach_catch(py, move || {
        msm::prepare_msm_ate_bounds(strata_of(strata), lambda_value, &ctx)
            .map(PreparedMsmPoint)
            .map_err(crate::py_err)
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PointQuantityIn {
    quantity: ScientificQuantityWire,
    values: Vec<f64>,
}

fn quantity_of(wire: ScientificQuantityWire) -> Result<ScientificQuantity, String> {
    ScientificQuantity::try_from(wire).map_err(String::from)
}

/// The sensitivity artifact of an MSM analysis as container bytes; Python consumes the
/// bytes into a `SensitivityArtifact` (recomputing its identity and decision outcome).
#[pyfunction]
#[pyo3(signature = (
    strata, lambda_max, grid_points, decision_threshold, tolerance, effect_json,
    point_quantities_json, actions_json, causal_contract_id, artifact_id,
    memory_bytes=None, cancel=None
))]
#[doc(hidden)]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn msm_sensitivity_artifact_run<'py>(
    py: Python<'py>,
    strata: Vec<StratumTuple>,
    lambda_max: f64,
    grid_points: Option<usize>,
    decision_threshold: Option<f64>,
    tolerance: Option<f64>,
    effect_json: &str,
    point_quantities_json: &str,
    actions_json: &str,
    causal_contract_id: &str,
    artifact_id: &str,
    memory_bytes: Option<crate::bridge::Limit<u64>>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<(Option<Bound<'py, PyBytes>>, Option<String>)> {
    let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
    let effect = match crate::bridge::from_str_bounded::<ScientificQuantityWire>(
        crate::bridge::admit_text(effect_json)?,
    )
    .map_err(|e| e.to_string())
    .and_then(quantity_of)
    {
        Ok(effect) => effect,
        Err(message) => return Ok((None, Some(declaration_refusal(&message)))),
    };
    let wires: Vec<PointQuantityIn> =
        match crate::bridge::from_str_bounded(crate::bridge::admit_text(point_quantities_json)?) {
            Ok(wires) => wires,
            Err(error) => return Ok((None, Some(declaration_refusal(&error.to_string())))),
        };
    let mut points = Vec::with_capacity(wires.len());
    for wire in wires {
        match quantity_of(wire.quantity) {
            Ok(quantity) => points.push((quantity, wire.values)),
            Err(message) => return Ok((None, Some(declaration_refusal(&message)))),
        }
    }
    let actions: Vec<ActionUtility> =
        match crate::bridge::from_str_bounded(crate::bridge::admit_text(actions_json)?) {
            Ok(actions) => actions,
            Err(error) => return Ok((None, Some(declaration_refusal(&error.to_string())))),
        };
    let spec = spec_of(lambda_max, grid_points, decision_threshold, tolerance, None);
    let (causal_contract_id, artifact_id) = (causal_contract_id.to_owned(), artifact_id.to_owned());
    let ctx = crate::transport_common::execution_context(0, memory_bytes, cancel);
    let (bytes, refusal) = detach_catch(py, move || {
        let result = match msm_sensitivity(&strata_of(strata), &spec, &ctx) {
            Ok(result) => result,
            Err(error) => return Ok((None, Some(msm_refusal(&error)))),
        };
        let artifact =
            match msm_sensitivity_artifact(&result, &effect, &points, actions, &causal_contract_id)
            {
                Ok(artifact) => artifact,
                Err(error) => return Ok((None, Some(io_refusal(&error)))),
            };
        // The container retains the identity digests a consumer holds for the artifact.
        let wrapped = artifact.to_bytes(&artifact_id).and_then(|bytes| {
            crate::bridge::family_output_io(
                FAMILY_KIND,
                &serde_json::to_value(artifact.identity())
                    .map_err(|error| IoError::Convert(error.to_string()))?,
                &bytes,
            )
        });
        Ok(match wrapped {
            Ok(container) => (Some(container), None),
            Err(error) => (None, Some(io_refusal(&error))),
        })
    })?;
    Ok((bytes.map(|bytes| PyBytes::new(py, &bytes)), refusal))
}

/// The empirical strata of a supplemental sample as stratum tuples. `columns` are the
/// treatment, the outcome and then the adjustment set; `control` and `active` are the query's
/// two treatment levels. The sample's bytes are admitted against the call's memory budget.
#[pyfunction]
#[pyo3(signature = (columns, control, active, *, memory_limit_bytes=None, cancel=None))]
#[doc(hidden)]
fn msm_empirical_strata(
    columns: Vec<numpy::PyReadonlyArray1<'_, f64>>,
    control: f64,
    active: f64,
    memory_limit_bytes: Option<crate::bridge::Limit<u64>>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<Vec<StratumTuple>> {
    let memory_limit_bytes = memory_limit_bytes.map(crate::bridge::Limit::get);
    let mut ctx = crate::py_execution_context_cancel(0, 1, cancel);
    if memory_limit_bytes.is_some() && ctx.memory_limit_bytes().is_none() {
        ctx = ctx.with_memory_limit(memory_limit_bytes);
    }
    let bytes = columns
        .iter()
        .try_fold(0_u64, |total, column| total.checked_add(column.as_array().len() as u64 * 16))
        .ok_or_else(|| crate::value_err("input size overflow"))?;
    let _hold = ctx.acquire_admission(0, bytes).map_err(|e| crate::value_err(e.to_string()))?;
    let columns: Vec<Vec<f64>> =
        columns.iter().map(|c| crate::float_buffers::logical(c).into_owned()).collect();
    let strata = antecedent::analysis::sensitivity_range::msm_strata_of_columns(
        &columns, control, active, &ctx,
    )
    .map_err(crate::py_err)?;
    Ok(strata
        .into_iter()
        .map(|s| {
            (
                s.mass,
                s.propensity,
                s.treated.values,
                s.treated.probabilities,
                s.control.values,
                s.control.probabilities,
            )
        })
        .collect())
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PreparedMsm>()?;
    module.add_class::<PreparedMsmPoint>()?;
    module.add_function(wrap_pyfunction!(msm_prepare, module)?)?;
    module.add_function(wrap_pyfunction!(msm_prepare_point, module)?)?;
    module.add_function(wrap_pyfunction!(msm_sensitivity_run, module)?)?;
    module.add_function(wrap_pyfunction!(msm_empirical_strata, module)?)?;
    module.add_function(wrap_pyfunction!(msm_sensitivity_artifact_run, module)?)?;
    Ok(())
}
