//! Policy values when a unit's response depends on the policy's treatment of others.
//!
//! The declaration (clusters, neighbourhood, exposure mapping, response model, observed rows
//! and policies) is JSON; the exposure laws, the cluster bootstrap, the decision and every
//! refusal are Rust's.
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::dependent_policy::{DecisionReceipt, Evaluation, Refusal, Request};
use pyo3::prelude::*;
use serde_json::json;

use crate::distribution_api::PyJointDistributionArtifact;

fn refusal_error(error: &Refusal, ctx: &antecedent::prelude::ExecutionContext) -> PyErr {
    let text = error.to_string();
    if ctx.cancellation.is_cancelled() {
        crate::CausalCancelledError::new_err(text)
    } else if text.contains("memory limit")
        || text.contains("admission")
        || text.contains("exceeds")
    {
        crate::CausalResourceError::new_err(text)
    } else {
        crate::value_err(text)
    }
}

fn report(evaluation: &Evaluation) -> String {
    json!({
        "policies": evaluation.policy_ids,
        "value": evaluation.point,
        "standard_error": evaluation.standard_error,
        "interval": evaluation.interval,
        "kept_resamples": evaluation.kept_resamples,
        "dropped_resamples": evaluation.dropped_resamples,
        "structure_identity": evaluation.structure_identity,
        "source_identity": evaluation.source_identity,
    })
    .to_string()
}

type Produced = (String, String, PyJointDistributionArtifact, String);

fn output(
    result: &antecedent::design::decision_eval::DecisionResult,
    contract: &antecedent::analysis::inverse_query::DecisionContract,
    evaluation: Evaluation,
) -> PyResult<Produced> {
    let summary = report(&evaluation);
    let law = PyJointDistributionArtifact { artifact: evaluation.law, source_claim: None };
    let result_json = antecedent::design::decision_artifact::result_to_json(result, &law.artifact)
        .map_err(|e| crate::serialization_err(e.to_string()))?;
    let result_json = crate::decision_api::with_outcome(&result_json, result)?;
    let contract_json = antecedent::design::decision_artifact::contract_to_json(contract)
        .map_err(|e| crate::serialization_err(e.to_string()))?;
    Ok((result_json, contract_json, law, summary))
}

/// Evaluate the declared policies and decide among them; returns the decision, the
/// contract, the aligned law, the value report and the retained receipt bytes.
#[pyfunction]
fn dependent_policy_produce(
    py: Python<'_>,
    request_json: &str,
    contract_json: &str,
    seed: u64,
) -> PyResult<(String, String, PyJointDistributionArtifact, String, Vec<u8>)> {
    let ctx = crate::execution_api::context(seed);
    let declared_bytes = (request_json.len() as u64).saturating_add(contract_json.len() as u64);
    if ctx.memory_limit_bytes().is_some_and(|limit| declared_bytes > limit) {
        return Err(crate::CausalResourceError::new_err(
            "dependent policy declaration exceeds memory limit",
        ));
    }
    if ctx.cancellation.is_cancelled() {
        return Err(crate::CausalCancelledError::new_err("dependent policy evaluation cancelled"));
    }
    let request: Request =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(request_json)?)
            .map_err(|e| crate::value_err(format!("invalid dependent policy declaration: {e}")))?;
    let contract = antecedent::design::decision_artifact::contract_from_json_within(
        contract_json,
        &crate::transport_common::execution_context(0, None, None),
    )
    .map_err(|e| crate::serialization_err(e.to_string()))?;
    crate::detach_catch(py, move || {
        let (receipt, result, evaluation) =
            DecisionReceipt::produce(request, contract.clone(), &ctx)
                .map_err(|error| refusal_error(&error, &ctx))?;
        let bytes = receipt.to_bytes().map_err(|error| refusal_error(&error, &ctx))?;
        let (result_json, contract_json, law, summary) = output(&result, &contract, evaluation)?;
        Ok((result_json, contract_json, law, summary, bytes))
    })
}

/// Replay retained receipt bytes: every fit, exposure law, resample and decision.
#[pyfunction]
#[pyo3(signature = (bytes, retained_text, seed, expected_structure=None))]
fn dependent_policy_consume(
    py: Python<'_>,
    bytes: &[u8],
    retained_text: &str,
    seed: u64,
    expected_structure: Option<&str>,
) -> PyResult<Produced> {
    let ctx = crate::execution_api::context(seed);
    if ctx.memory_limit_bytes().is_some_and(|limit| bytes.len() as u64 > limit) {
        return Err(crate::CausalResourceError::new_err(
            "dependent policy receipt exceeds memory limit",
        ));
    }
    if ctx.cancellation.is_cancelled() {
        return Err(crate::CausalCancelledError::new_err("dependent policy replay cancelled"));
    }
    let retained = antecedent::io::RetainedArtifactIdentity::from_hex(retained_text)
        .map_err(|e| crate::value_err(e.to_string()))?;
    let bytes = bytes.to_vec();
    let expected = expected_structure.map(str::to_owned);
    crate::detach_catch(py, move || {
        let (receipt, result, evaluation) =
            DecisionReceipt::consume_expecting(&bytes, &retained, expected.as_deref(), &ctx)
                .map_err(|error| refusal_error(&error, &ctx))?;
        let contract = receipt.contract().map_err(|error| refusal_error(&error, &ctx))?;
        output(&result, &contract, evaluation)
    })
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(dependent_policy_produce, module)?)?;
    module.add_function(wrap_pyfunction!(dependent_policy_consume, module)?)?;
    Ok(())
}
