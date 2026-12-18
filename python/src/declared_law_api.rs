//! Python bridge for a declared Gaussian law and the consumers that take one.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::declared_law::{
    assess_gaussian, conformal_gaussian, decide_gaussian, describe_gaussian, gaussian_set,
    gaussian_state_family, identity_json, load_distribution, reconcile_gaussian, store_gaussian,
};
use antecedent::io::distribution_artifact::DistributionIdentity;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyFloat, PyList};
use serde_json::Value as Json;

use crate::measurement_model_api::parse;
use crate::nowcast_api::parse_reconciliation;
use crate::transport_common::execution_context;

/// The saved-study kind `ExportedArtifact` writes for a decision contract
/// (`antecedent.decision.Contract.export`).
const CONTRACT_KIND: &str = "decision_contract_v1";

type Refused<T> = (Option<T>, Option<String>);

fn refused(message: String) -> Refused<String> {
    (
        None,
        Some(
            serde_json::json!({
                "code": "invalid_argument",
                "detail": "declared_law.invalid",
                "message": message,
            })
            .to_string(),
        ),
    )
}

fn run(value: Result<Json, String>) -> Refused<String> {
    match value {
        Ok(json) => (Some(json.to_string()), None),
        Err(message) => refused(message),
    }
}

#[pyfunction]
fn declared_law_describe(wire_json: &str) -> Refused<String> {
    run(describe_gaussian(wire_json))
}

#[pyfunction]
fn declared_law_store(
    py: Python<'_>,
    wire_json: &str,
    draws: usize,
    seed: u64,
) -> Refused<(Py<PyBytes>, String)> {
    let ctx = execution_context(0, None, None);
    match store_gaussian(wire_json, draws, seed, &ctx) {
        Ok((bytes, identity)) => match identity_json(&identity) {
            Ok(json) => (Some((PyBytes::new(py, &bytes).unbind(), json)), None),
            Err(message) => (None, refused(message).1),
        },
        Err(message) => (None, refused(message).1),
    }
}

#[pyfunction]
fn declared_law_load(bytes: &[u8], identity_json_text: &str) -> Refused<String> {
    if let Some(refusal) =
        crate::bridge::oversize_refusal(bytes.len(), "declared_law", "declared_law.input_too_large")
    {
        return (None, Some(refusal));
    }
    if let Some(refusal) = crate::bridge::oversize_refusal(
        identity_json_text.len(),
        "declared_law",
        "declared_law.input_too_large",
    ) {
        return (None, Some(refusal));
    }
    let identity: DistributionIdentity = match crate::bridge::from_str_bounded(identity_json_text) {
        Ok(identity) => identity,
        Err(error) => return refused(error.to_string()),
    };
    let ctx = execution_context(0, None, None);
    run(load_distribution(bytes, &identity, &ctx))
}

#[pyfunction]
fn declared_law_reconcile(wire_json: &str, plan_json: &str) -> Refused<String> {
    let plan = match parse_reconciliation(&match parse(plan_json, "reconciliation") {
        Ok(value) => value,
        Err(error) => return refused(error.to_string()),
    }) {
        Ok(plan) => plan,
        Err(error) => return refused(error.to_string()),
    };
    let ctx = execution_context(0, None, None);
    match reconcile_gaussian(wire_json, &plan, &ctx) {
        Ok(reconciled) => run(Ok(serde_json::json!({
            "law_identity": reconciled.law_identity().to_hex(),
            "unit": reconciled.measurement().unit(),
            "dimension": reconciled.draws().dimension(),
        }))),
        Err(message) => refused(message),
    }
}

#[pyfunction]
fn declared_law_decide(
    wire_json: &str,
    contract: &[u8],
    contract_identity: &str,
    draws: usize,
    seed: u64,
) -> Refused<String> {
    let contract = match crate::bridge::family_input_io(contract, CONTRACT_KIND) {
        Ok(family) => family,
        Err(error) => return refused(error.to_string()),
    };
    let ctx = execution_context(0, None, None);
    run(decide_gaussian(wire_json, &contract, contract_identity, draws, seed, &ctx))
}

// The public API applies Python float() to every element, including
// strings and scalar subclasses. Avoid the intermediate list for common
// numeric inputs without invoking a user conversion twice.
fn outcome_values(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(array) = obj.cast_exact::<numpy::PyArray1<f64>>() {
        use numpy::{PyArrayMethods, PyUntypedArrayMethods};
        if array.is_aligned()
            && let Ok(read) = array.try_readonly()
        {
            return Ok(crate::float_buffers::logical(&read).into_owned());
        }
    }
    let float = obj.py().get_type::<PyFloat>();
    let convert = |item: Bound<'_, PyAny>| {
        if let Ok(value) = item.cast_exact::<PyFloat>() {
            Ok(value.value())
        } else {
            float.call1((item,))?.extract::<f64>()
        }
    };
    // PyList's Rust iterator caps its length at entry. Only use it when
    // conversion cannot call back into Python and extend the source list.
    if let Ok(list) = obj.cast_exact::<PyList>()
        && let Some(values) = list
            .iter()
            .map(|item| item.cast_exact::<PyFloat>().ok().map(pyo3::types::PyFloatMethods::value))
            .collect::<Option<Vec<_>>>()
    {
        return Ok(values);
    }
    obj.try_iter()?.map(|item| convert(item?)).collect()
}

#[pyfunction]
fn declared_law_conformal(
    wire_json: &str,
    outcomes: &Bound<'_, PyAny>,
    alpha: f64,
) -> PyResult<Refused<String>> {
    let outcomes = outcome_values(outcomes)?;
    let ctx = execution_context(0, None, None);
    Ok(run(conformal_gaussian(wire_json, &outcomes, alpha, &ctx)))
}

#[pyfunction]
fn declared_law_assess(wire_json: &str, outcomes: &Bound<'_, PyAny>) -> PyResult<Refused<String>> {
    let outcomes = outcome_values(outcomes)?;
    let ctx = execution_context(0, None, None);
    Ok(run(assess_gaussian(wire_json, &outcomes, &ctx)))
}

#[pyfunction]
fn declared_law_set(wire_json: &str) -> Refused<String> {
    run(gaussian_set(wire_json))
}

#[pyfunction]
fn declared_law_state_family(wire_json: &str) -> Refused<String> {
    let ctx = execution_context(0, None, None);
    run(gaussian_state_family(wire_json, &ctx))
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(declared_law_describe, module)?)?;
    module.add_function(wrap_pyfunction!(declared_law_store, module)?)?;
    module.add_function(wrap_pyfunction!(declared_law_load, module)?)?;
    module.add_function(wrap_pyfunction!(declared_law_reconcile, module)?)?;
    module.add_function(wrap_pyfunction!(declared_law_decide, module)?)?;
    module.add_function(wrap_pyfunction!(declared_law_conformal, module)?)?;
    module.add_function(wrap_pyfunction!(declared_law_assess, module)?)?;
    module.add_function(wrap_pyfunction!(declared_law_set, module)?)?;
    module.add_function(wrap_pyfunction!(declared_law_state_family, module)?)?;
    Ok(())
}
