//! The conditional joint law of a linear-Gaussian composition given aggregate and interval
//! evidence.
//!
//! Python states the evidence (sums, means and weighted combinations of named variables, each
//! with a recorded value and an optional noise variance or an interval); the law, its identity,
//! the exact conditioning step or the weighted draws, the artifact and every refusal are
//! Rust's. A refusal comes back as structured JSON for the Python layer to raise.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::observation_query::{
    AggregateEvidence, AggregateObservationRequest, AggregateSampling, ContinuousAggregate,
    ObservationClaim,
};
use pyo3::prelude::*;
use serde_json::{Map, Value as Json};

use super::{Claimed, Refused, claimed, execution_context, refused};
use crate::measurement_model_api::{list, object, parse, real, small, text, unsigned};
use crate::mechanism_composition_api::PreparedCompositionHandle;

/// A bound that is `null` is unbounded on that side.
fn bound(map: &Map<String, Json>, key: &str, open: f64) -> PyResult<f64> {
    match map.get(key) {
        None | Some(Json::Null) => Ok(open),
        Some(_) => real(map, key),
    }
}

fn parse_terms(map: &Map<String, Json>) -> PyResult<Vec<(String, f64)>> {
    list(map, "terms")?
        .iter()
        .map(|entry| {
            let pair = entry.as_array().filter(|p| p.len() == 2 && p[0].is_string());
            pair.and_then(|p| {
                p[1].as_f64().map(|weight| (p[0].as_str().unwrap_or_default().to_owned(), weight))
            })
            .ok_or_else(|| crate::value_err("`terms` must hold [variable, weight] pairs"))
        })
        .collect()
}

fn parse_evidence(value: &Json) -> PyResult<AggregateEvidence> {
    let map = object(value, "aggregate evidence")?;
    let aggregate = ContinuousAggregate::weighted(text(map, "name")?, parse_terms(map)?);
    match text(map, "kind")?.as_str() {
        "value" => Ok(AggregateEvidence::Value {
            aggregate,
            value: real(map, "value")?,
            noise_variance: match map.get("noise_variance") {
                None | Some(Json::Null) => None,
                Some(_) => Some(real(map, "noise_variance")?),
            },
        }),
        "interval" => Ok(AggregateEvidence::Interval {
            aggregate,
            lower: bound(map, "lower", f64::NEG_INFINITY)?,
            upper: bound(map, "upper", f64::INFINITY)?,
        }),
        other => Err(crate::value_err(format!("unknown aggregate evidence kind `{other}`"))),
    }
}

fn parse_request(value: &Json) -> PyResult<AggregateObservationRequest> {
    let map = object(value, "aggregate observation request")?;
    let sampling = match map.get("sampling") {
        None | Some(Json::Null) => None,
        Some(sampling) => {
            let inner = object(sampling, "sampling")?;
            Some(AggregateSampling {
                draws: small(inner, "draws")?,
                seed: unsigned(inner, "seed")?,
            })
        }
    };
    Ok(AggregateObservationRequest {
        outcome: text(map, "outcome")?,
        interventions: super::parse_real_pairs(map, "interventions")?,
        observed: super::parse_real_pairs(map, "observed")?,
        aggregates: list(map, "aggregates")?
            .iter()
            .map(parse_evidence)
            .collect::<PyResult<Vec<_>>>()?,
        sampling,
    })
}

/// The conditional joint law given aggregate and interval evidence on a prepared composition.
#[pyfunction]
#[pyo3(signature = (handle, request_json, *, cancel=None, memory_limit_bytes=None))]
pub(super) fn observation_query_observe_aggregates(
    py: Python<'_>,
    handle: PyRef<'_, PreparedCompositionHandle>,
    request_json: &str,
    cancel: Option<crate::PyCancellationToken>,
    memory_limit_bytes: Option<crate::bridge::Limit<u64>>,
) -> PyResult<Refused<Claimed>> {
    let request = parse_request(&parse(request_json, "aggregate observation request")?)?;
    let inner = handle.inner.clone();
    let memory_limit_bytes = memory_limit_bytes.map(crate::bridge::Limit::get);
    let outcome = crate::detach_catch(py, move || {
        let ctx = execution_context(0, memory_limit_bytes, cancel);
        Ok(inner.observe_aggregates(&request, &ctx))
    })?;
    Ok(claimed(py, outcome))
}

/// `P(variable <= t)` under the conditional law stored in an artifact. A Gaussian law declares
/// it; a weighted draw set declares no CDF and the call raises the unsupported refusal.
#[pyfunction]
#[pyo3(signature = (artifact, variable, t, *, cancel=None))]
pub(super) fn observation_query_conditional_cdf(
    py: Python<'_>,
    artifact: &[u8],
    variable: &str,
    t: f64,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<Refused<f64>> {
    let bytes = artifact.to_vec();
    let variable = variable.to_owned();
    let outcome = crate::detach_catch(py, move || {
        let ctx = execution_context(0, None, cancel);
        match ObservationClaim::from_artifact(&bytes, None, &ctx) {
            Err(refusal) => Ok(refused::<f64>(&refusal)),
            Ok(claim) => {
                let law = claim.conditional_law().ok_or_else(|| {
                    crate::value_err("the artifact does not hold a conditional law")
                })?;
                law.cdf(&variable, t)
                    .map(|value| (Some(value), None))
                    .map_err(|error| crate::unsupported_message(error.to_string()))
            }
        }
    })?;
    Ok(outcome)
}
