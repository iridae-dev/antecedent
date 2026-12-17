//! Shared native machinery of the retained programs.
//!
//! A retained program compiles once, then executes on any seed and returns its result as
//! `(json, artifact bytes)`. The refusal translation, the family-prefixed malformed-query
//! error, the seeded run and the payload tail are the same for every such program, so
//! they live here as concrete bodies and each binding module keeps only its own query
//! construction and payload fields.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::prelude::ExecutionContext;
use pyo3::prelude::*;

use crate::{detach_catch, py_err, py_execution_context};

/// The result of a retained program: its JSON and its exported artifact bytes.
pub(crate) type EffectPayload = (String, Vec<u8>);

/// A reason-coded facade error as its Python class: `invalid_argument` is the value
/// class, every other registered refusal the unsupported class, each with its
/// `reason_code`. An error with no runtime reason code keeps its generic conversion.
pub(crate) fn refused_facade(error: antecedent::CausalError) -> PyErr {
    let text = error.to_string();
    let Some((code, message)) = antecedent::reason::reason_code::split_prefix(&text) else {
        return py_err(error);
    };
    if !antecedent::reason::reason_code::is_runtime_refusal(code) {
        return py_err(error);
    }
    if code == "invalid_argument" {
        return crate::value_err_code(code, message);
    }
    crate::refusal(code, message)
}

/// A malformed call is the documented `<family>.invalid_query` detail under
/// `invalid_argument`, not a schema error.
pub(crate) fn invalid_query_in(family: &str, message: &dyn std::fmt::Display) -> PyErr {
    crate::with_reason_code(
        crate::value_err(format!("{family}.invalid_query: {message}")),
        "invalid_argument",
    )
}

/// The JSON and artifact bytes of a program result as the Python tuple.
pub(crate) fn effect_payload(json: &serde_json::Value, artifact: Vec<u8>) -> EffectPayload {
    (json.to_string(), artifact)
}

/// Execute a retained program on `seed` with a single-thread production context, off the
/// interpreter lock. The context carries no cancellation token.
pub(crate) fn run_seeded(
    py: Python<'_>,
    seed: u64,
    execute: &(dyn Fn(&ExecutionContext) -> PyResult<EffectPayload> + Sync),
) -> PyResult<EffectPayload> {
    let ctx = py_execution_context(seed, 1);
    detach_catch(py, move || execute(&ctx))
}
