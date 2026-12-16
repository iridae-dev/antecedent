//! Python bindings for cross-world edge contrasts on a fixed Markovian DAG.
//!
//! The Python layer owns names and argument shapes; the check, the coupled
//! abduction-action-prediction operation and the artifact consumer are the Rust
//! route's, so a Python answer is the Rust answer bit for bit.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::cross_world::{
    CrossWorldEffect, CrossWorldOptions, compile_cross_world_effect, consume_cross_world_artifact,
    consume_cross_world_artifact_for_data,
};
use antecedent::data::TableView;
use antecedent::gcm::NestedOutcomeMechanism;
use antecedent::query::CrossWorldQuery;
use pyo3::prelude::*;

use crate::{
    dag_from_named_edges, detach_catch, py_err, py_execution_context, tabular_from_py_columns,
};

/// A facade failure as its Python class: a reason-coded refusal is the registered
/// unsupported class (a malformed query the value class) with its `reason_code`. The
/// facade has already spelled a named variable with its column name.
fn refused(error: antecedent::CausalError) -> PyErr {
    let text = error.to_string();
    let Some((code, message)) = antecedent::reason::reason_code::split_prefix(&text) else {
        return py_err(error);
    };
    if !antecedent::reason::reason_code::is_runtime_refusal(code) {
        return py_err(error);
    }
    let message = message.to_string();
    if code == "invalid_argument" {
        return crate::value_err_code(code, message);
    }
    crate::refusal(code, message)
}

/// A malformed query (an unknown variable name, an edge the graph lacks) is the
/// documented `cross_world.invalid_query` detail under `invalid_argument`, the
/// same as the Rust route, not a schema error.
fn invalid_query(message: impl std::fmt::Display) -> PyErr {
    crate::with_reason_code(
        crate::value_err(format!("cross_world.invalid_query: {message}")),
        "invalid_argument",
    )
}

fn mechanism_of(tag: &str) -> PyResult<NestedOutcomeMechanism> {
    match tag {
        "linear_gaussian" => Ok(NestedOutcomeMechanism::LinearGaussian),
        "non_separable_basis" => Ok(NestedOutcomeMechanism::NonSeparableBasis),
        other => Err(crate::value_err(format!(
            "unknown mechanism {other:?}; use \"linear_gaussian\" or \"non_separable_basis\""
        ))),
    }
}

/// The result as JSON (point, per-unit effects, witness, query text) and the
/// exported artifact bytes.
fn payload(effect: &CrossWorldEffect) -> PyResult<(String, Vec<u8>)> {
    let artifact = effect.export_artifact().map_err(py_err)?;
    let json = serde_json::json!({
        "point": effect.point,
        "point_bits": format!("{:016x}", effect.point.to_bits()),
        "unit_effects": effect.unit_effects.as_ref(),
        "data_digest": effect.data_digest,
        "independently_verified": effect.independently_verified,
        "witness": effect.witness,
        "query_text": effect.query.canonical_text(),
        "mechanism": match effect.mechanism {
            NestedOutcomeMechanism::LinearGaussian => "linear_gaussian",
            NestedOutcomeMechanism::NonSeparableBasis => "non_separable_basis",
        },
    });
    Ok((json.to_string(), artifact))
}

/// Evaluate a path-specific edge contrast: `(json, artifact bytes)`.
#[pyfunction]
#[pyo3(signature = (names, columns, edges, treatment, outcome, control, active, intervened_edges, *, mechanism="linear_gaussian", interval_requested=false, seed=0))]
#[allow(clippy::too_many_arguments, reason = "one native entry mirrors the Python signature")]
fn evaluate_cross_world_edge_contrast(
    py: Python<'_>,
    names: Vec<String>,
    columns: Vec<Bound<'_, PyAny>>,
    edges: Vec<(String, String)>,
    treatment: String,
    outcome: String,
    control: f64,
    active: f64,
    intervened_edges: Vec<(String, String)>,
    mechanism: &str,
    interval_requested: bool,
    seed: u64,
) -> PyResult<(String, Vec<u8>)> {
    with_plan(
        py,
        names,
        columns,
        edges,
        treatment,
        outcome,
        control,
        active,
        intervened_edges,
        mechanism,
        interval_requested,
        seed,
        |program, ctx| payload(&program.execute(ctx).map_err(refused)?),
    )
}

/// Bind a path-specific edge contrast without fitting.
#[pyfunction]
#[pyo3(signature = (names, columns, edges, treatment, outcome, control, active, intervened_edges, *, mechanism="linear_gaussian", interval_requested=false, seed))]
#[allow(clippy::too_many_arguments, reason = "one native entry mirrors the Python signature")]
fn prepare_cross_world_edge_contrast(
    py: Python<'_>,
    names: Vec<String>,
    columns: Vec<Bound<'_, PyAny>>,
    edges: Vec<(String, String)>,
    treatment: String,
    outcome: String,
    control: f64,
    active: f64,
    intervened_edges: Vec<(String, String)>,
    mechanism: &str,
    interval_requested: bool,
    seed: u64,
) -> PyResult<NativeCrossWorldPlan> {
    with_plan(
        py,
        names,
        columns,
        edges,
        treatment,
        outcome,
        control,
        active,
        intervened_edges,
        mechanism,
        interval_requested,
        seed,
        |program, _| Ok(NativeCrossWorldPlan(program)),
    )
}

#[allow(clippy::too_many_arguments, reason = "shared binding for the two native entry points")]
fn with_plan<T: Send>(
    py: Python<'_>,
    names: Vec<String>,
    columns: Vec<Bound<'_, PyAny>>,
    edges: Vec<(String, String)>,
    treatment: String,
    outcome: String,
    control: f64,
    active: f64,
    intervened_edges: Vec<(String, String)>,
    mechanism: &str,
    interval_requested: bool,
    seed: u64,
    finish: impl FnOnce(
        antecedent::cross_world::CompiledCrossWorldEffect,
        &antecedent::prelude::ExecutionContext,
    ) -> PyResult<T>
    + Send,
) -> PyResult<T> {
    let mechanism = mechanism_of(mechanism)?;
    let data = tabular_from_py_columns(names, columns)?;
    detach_catch(py, move || {
        let id = |name: &str| {
            data.schema()
                .id_of(name)
                .map_err(|_| invalid_query(format!("unknown variable {name:?}")))
        };
        for (a, b) in edges.iter().chain(&intervened_edges) {
            id(a)?;
            id(b)?;
        }
        let graph = dag_from_named_edges(data.schema(), &edges)?;
        let pair = |(a, b): &(String, String)| Ok((id(a)?, id(b)?));
        let graph_edges = edges.iter().map(pair).collect::<PyResult<Vec<_>>>()?;
        let chosen = intervened_edges.iter().map(pair).collect::<PyResult<Vec<_>>>()?;
        let query = CrossWorldQuery::path_specific(
            id(&treatment)?,
            id(&outcome)?,
            control,
            active,
            &graph_edges,
            &chosen,
        )
        .map_err(invalid_query)?;
        let ctx = py_execution_context(seed, 1);
        let program = compile_cross_world_effect(
            graph,
            data,
            query,
            CrossWorldOptions { mechanism, interval_requested },
            &ctx,
        )
        .map_err(refused)?;
        finish(program, &ctx)
    })
}

/// Consume a cross-world artifact by recomputing it: `(json, artifact bytes)`.
#[pyfunction]
#[pyo3(signature = (artifact, *, seed=0, expected_data_digest=None))]
fn consume_cross_world_edge_contrast_artifact(
    py: Python<'_>,
    artifact: &[u8],
    seed: u64,
    expected_data_digest: Option<String>,
) -> PyResult<(String, Vec<u8>)> {
    detach_catch(py, move || {
        let ctx = py_execution_context(seed, 1);
        let effect = match expected_data_digest {
            Some(digest) => consume_cross_world_artifact_for_data(artifact, &digest, &ctx),
            None => consume_cross_world_artifact(artifact, &ctx),
        }
        .map_err(|e| crate::serialization_err(e.to_string()))?;
        payload(&effect)
    })
}

#[pyclass(frozen, skip_from_py_object)]
struct NativeCrossWorldPlan(antecedent::cross_world::CompiledCrossWorldEffect);
#[pymethods]
impl NativeCrossWorldPlan {
    fn run(&self, py: Python<'_>, seed: u64) -> PyResult<(String, Vec<u8>)> {
        let ctx = py_execution_context(seed, 1);
        detach_catch(py, move || {
            let effect = self.0.execute(&ctx).map_err(refused)?;
            payload(&effect)
        })
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NativeCrossWorldPlan>()?;
    module.add_function(wrap_pyfunction!(prepare_cross_world_edge_contrast, module)?)?;
    module.add_function(wrap_pyfunction!(evaluate_cross_world_edge_contrast, module)?)?;
    module.add_function(wrap_pyfunction!(consume_cross_world_edge_contrast_artifact, module)?)?;
    Ok(())
}
