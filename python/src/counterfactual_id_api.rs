//! Python bindings for counterfactual identification of the effect of
//! treatment on the treated on a bounded ADMG.
//!
//! The Python layer owns names and argument shapes; identification, evaluation
//! and the artifact consumer are the Rust route's, so a Python answer is the
//! Rust answer bit for bit.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::counterfactual_id::{
    CounterfactualIdConsumeLimits, CounterfactualIdEffect, CounterfactualIdOptions,
    PreparedCounterfactualId, consume_counterfactual_id_artifact,
    consume_counterfactual_id_artifact_for_data, prepare_counterfactual_id,
};
use antecedent::estimate::{DiscreteAxis, ExactDiscreteLaw, LawTolerance};
use antecedent::execution::SearchLimits;
use antecedent::graph::{Admg, DenseNodeId};
use antecedent::io::counterfactual_id_artifact::CounterfactualIdArtifactError;
use antecedent::prelude::{Value, VariableId};
use antecedent::query::CounterfactualEventQuery;
use antecedent::schema::RegimeId;
use pyo3::prelude::*;

use crate::{detach_catch, py_err, py_execution_context};

/// A reason-coded facade error as its Python class: `invalid_argument` is the
/// value class, every other registered refusal the unsupported class, each with
/// its `reason_code`.
fn refused(error: antecedent::CausalError) -> PyErr {
    let text = error.to_string();
    let Some((code, rest)) = antecedent::reason::reason_code::split_prefix(&text) else {
        return py_err(error);
    };
    if !antecedent::reason::reason_code::is_runtime_refusal(code) {
        return py_err(error);
    }
    if code == "invalid_argument" {
        return crate::value_err_code(code, rest);
    }
    crate::refusal(code, rest)
}

/// A malformed call (unknown names, a law of the wrong shape) is the
/// `counterfactual_id.invalid_query` detail under `invalid_argument`.
fn invalid_query(message: impl std::fmt::Display) -> PyErr {
    crate::with_reason_code(
        crate::value_err(format!("counterfactual_id.invalid_query: {message}")),
        "invalid_argument",
    )
}

/// A consumer refusal with its registered `(reason code, detail)` pair.
fn artifact_refused(error: &CounterfactualIdArtifactError) -> PyErr {
    let (code, detail) = error.reason();
    let message = format!("{detail}: {error}");
    if code == "invalid_argument" {
        crate::value_err_code(code, message)
    } else {
        crate::refusal(code, message)
    }
}

/// The result as JSON and the exported artifact bytes.
fn payload(effect: &CounterfactualIdEffect) -> PyResult<(String, Vec<u8>)> {
    let artifact = effect.export_artifact().map_err(py_err)?;
    let derivation = effect.derivation();
    let json = serde_json::json!({
        "probability": effect.probability,
        "probability_bits": format!("{:016x}", effect.probability.to_bits()),
        "conditioning_probability": effect.conditioning_probability,
        "outcome_distribution": effect.outcome_distribution,
        "counterfactual_mean": effect.counterfactual_mean,
        "observed_mean": effect.observed_mean,
        "effect": effect.effect,
        "data_digest": effect.data_digest,
        "independently_verified": effect.independently_verified,
        "derivation": derivation.canonical_text(),
        "counterfactual_graph": derivation.counterfactual_graph,
        "search": derivation.search,
        "query_text": derivation.query_text,
        "names": effect.names(),
    });
    Ok((json.to_string(), artifact))
}

/// A decided query: evaluate it on any law of its variables and levels
/// without identifying again.
#[pyclass(skip_from_py_object, frozen)]
struct NativePreparedCounterfactualId {
    prepared: PreparedCounterfactualId,
    levels: Vec<Vec<f64>>,
}

#[pymethods]
impl NativePreparedCounterfactualId {
    /// Evaluate on a law given as `probabilities` (a supplied exact law) or
    /// `counts` (an empirical count table), row-major over the variables in
    /// name order, last fastest: `(json, artifact bytes)`.
    #[pyo3(signature = (*, probabilities=None, counts=None, seed=0))]
    fn evaluate(
        &self,
        py: Python<'_>,
        probabilities: Option<Vec<f64>>,
        counts: Option<Vec<u64>>,
        seed: u64,
    ) -> PyResult<(String, Vec<u8>)> {
        let law = law_of(&self.levels, probabilities, counts)?;
        let prepared = self.prepared.clone();
        detach_catch(py, move || {
            let ctx = py_execution_context(seed, 1);
            let effect = prepared
                .compile_evaluation(law, &ctx)
                .and_then(|program| program.execute(&ctx))
                .map_err(refused)?;
            payload(&effect)
        })
    }

    #[pyo3(signature = (*, probabilities=None, counts=None, seed))]
    fn prepare(
        &self,
        py: Python<'_>,
        probabilities: Option<Vec<f64>>,
        counts: Option<Vec<u64>>,
        seed: u64,
    ) -> PyResult<NativeCounterfactualEvaluation> {
        let law = law_of(&self.levels, probabilities, counts)?;
        let prepared = self.prepared.clone();
        detach_catch(py, move || {
            let ctx = py_execution_context(seed, 1);
            let program = prepared.compile_evaluation(law, &ctx).map_err(refused)?;
            Ok(NativeCounterfactualEvaluation(program))
        })
    }

    /// Canonical text of the derivation.
    #[getter]
    fn derivation(&self) -> String {
        self.prepared.derivation().canonical_text()
    }

    /// The search accounting of the decision, as JSON.
    #[getter]
    fn search(&self) -> String {
        serde_json::to_string(&self.prepared.derivation().search).unwrap_or_default()
    }
}

fn law_of(
    levels: &[Vec<f64>],
    probabilities: Option<Vec<f64>>,
    counts: Option<Vec<u64>>,
) -> PyResult<ExactDiscreteLaw> {
    let axes: Vec<DiscreteAxis> = levels
        .iter()
        .enumerate()
        .map(|(i, l)| DiscreteAxis {
            variable: VariableId::from_raw(u32::try_from(i).unwrap_or(u32::MAX)),
            values: l.iter().map(|x| Value::f64(*x)).collect::<Vec<_>>().into(),
        })
        .collect();
    let tolerance = LawTolerance::default();
    match (probabilities, counts) {
        (Some(probabilities), None) => ExactDiscreteLaw::try_new(
            "target",
            RegimeId::from_raw(0),
            [],
            axes,
            probabilities,
            "python",
            tolerance,
        )
        .map_err(invalid_query),
        (None, Some(counts)) => {
            // Counts are caller data: a total beyond u64 is a refusal, never a wrapped (or
            // panicking) sum that would normalise against the wrong denominator.
            let total = counts
                .iter()
                .try_fold(0_u64, |sum, &count| sum.checked_add(count))
                .ok_or_else(|| invalid_query("the count table total exceeds 2**64 - 1"))?;
            if total == 0 {
                return Err(invalid_query("the count table is empty"));
            }
            #[allow(clippy::cast_precision_loss, reason = "counts are small cell totals")]
            let probabilities: Vec<f64> = counts.iter().map(|&c| c as f64 / total as f64).collect();
            ExactDiscreteLaw::try_empirical(
                "target",
                RegimeId::from_raw(0),
                [],
                axes,
                probabilities,
                "python",
                tolerance,
            )
            .and_then(|law| law.with_empirical_counts(counts))
            .map_err(invalid_query)
        }
        _ => Err(invalid_query("give exactly one of probabilities or counts")),
    }
}

/// Decide the effect of treatment on the treated once.
#[pyfunction]
#[pyo3(signature = (names, directed, bidirected, levels, treatment, active, observed, outcome, outcome_level, *, operations=20_000, depth=48, memory_bytes=None, interval_requested=false, seed=0, cancel=None))]
#[allow(clippy::too_many_arguments, reason = "one native entry mirrors the Python signature")]
fn prepare_counterfactual_id_native(
    py: Python<'_>,
    names: Vec<String>,
    directed: Vec<(String, String)>,
    bidirected: Vec<(String, String)>,
    levels: Vec<Vec<f64>>,
    treatment: String,
    active: f64,
    observed: f64,
    outcome: String,
    outcome_level: f64,
    operations: usize,
    depth: usize,
    memory_bytes: Option<crate::bridge::Limit<u64>>,
    interval_requested: bool,
    seed: u64,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<NativePreparedCounterfactualId> {
    let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
    let id = |name: &str| -> PyResult<u32> {
        names
            .iter()
            .position(|n| n == name)
            .and_then(|i| u32::try_from(i).ok())
            .ok_or_else(|| invalid_query(format!("unknown variable {name:?}")))
    };
    let n = u32::try_from(names.len()).map_err(invalid_query)?;
    let mut graph = Admg::with_variables(n);
    for (a, b) in &directed {
        graph
            .insert_directed(DenseNodeId::from_raw(id(a)?), DenseNodeId::from_raw(id(b)?))
            .map_err(invalid_query)?;
    }
    for (a, b) in &bidirected {
        graph
            .insert_bidirected(DenseNodeId::from_raw(id(a)?), DenseNodeId::from_raw(id(b)?))
            .map_err(invalid_query)?;
    }
    let query = CounterfactualEventQuery::effect_on_treated(
        VariableId::from_raw(id(&treatment)?),
        active,
        observed,
        VariableId::from_raw(id(&outcome)?),
        outcome_level,
    )
    .map_err(invalid_query)?;
    let mut options = CounterfactualIdOptions {
        limits: SearchLimits { operations, depth },
        interval_requested,
        ..CounterfactualIdOptions::default()
    };
    if let Some(bytes) = memory_bytes {
        options.memory_limit_bytes = bytes;
    }
    let kept_levels = levels.clone();
    let prepared = detach_catch(py, move || {
        let mut ctx = crate::py_execution_context_cancel(seed, 1, cancel);
        if memory_bytes.is_some() {
            ctx.set_memory_limit(memory_bytes);
        }
        prepare_counterfactual_id(graph, names, levels, &query, options, &ctx).map_err(refused)
    })?;
    Ok(NativePreparedCounterfactualId { prepared, levels: kept_levels })
}

/// Consume a counterfactual identification artifact by re-deriving and
/// recomputing it: `(json, artifact bytes)`. With `expected_data_digest` the
/// artifact's law must also carry that digest.
#[pyfunction]
#[pyo3(signature = (artifact, *, seed=0, memory_bytes=None, expected_data_digest=None))]
fn consume_counterfactual_id_artifact_native(
    py: Python<'_>,
    artifact: &[u8],
    seed: u64,
    memory_bytes: Option<crate::bridge::Limit<u64>>,
    expected_data_digest: Option<String>,
) -> PyResult<(String, Vec<u8>)> {
    let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
    detach_catch(py, move || {
        let mut ctx = py_execution_context(seed, 1);
        if memory_bytes.is_some() {
            ctx.set_memory_limit(memory_bytes);
        }
        let mut limits = CounterfactualIdConsumeLimits::default();
        if let Some(bytes) = memory_bytes {
            limits.search_memory_bytes = bytes;
        }
        let effect = match &expected_data_digest {
            Some(digest) => {
                consume_counterfactual_id_artifact_for_data(artifact, digest, limits, &ctx)
            }
            None => consume_counterfactual_id_artifact(artifact, limits, &ctx),
        }
        .map_err(|e| artifact_refused(&e))?;
        payload(&effect)
    })
}

#[pyclass(frozen, skip_from_py_object)]
struct NativeCounterfactualEvaluation(
    antecedent::counterfactual_id::CompiledCounterfactualIdEvaluation,
);
#[pymethods]
impl NativeCounterfactualEvaluation {
    fn run(&self, py: Python<'_>, seed: u64) -> PyResult<(String, Vec<u8>)> {
        let ctx = py_execution_context(seed, 1);
        detach_catch(py, move || {
            let effect = self.0.execute(&ctx).map_err(refused)?;
            payload(&effect)
        })
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NativeCounterfactualEvaluation>()?;
    module.add_class::<NativePreparedCounterfactualId>()?;
    module.add_function(wrap_pyfunction!(prepare_counterfactual_id_native, module)?)?;
    module.add_function(wrap_pyfunction!(consume_counterfactual_id_artifact_native, module)?)?;
    Ok(())
}
