//! Original effect-constancy artifact consumption feeding the original bank and point decision engines.
use std::collections::BTreeMap;

use antecedent::analysis::effect_constancy::EffectConstancyIdentity;
use antecedent::analysis::effect_constancy_consumers::{
    ConstancyConsumerError, ConstancyConsumers, ConstancyPolicyReview, ConstancyPriorRanking,
    PreparedConstancyReview, PriorPartitionBinding, TransportConstancyDiagnostic,
};
use antecedent::analysis::preference_decision::DecisionOutcome;
use antecedent::design::decision_artifact::{contract_from_json_within, mean_result_to_json};
use antecedent::io::quantity_wire::ScientificQuantityWire;
use antecedent::io::{
    EstimandFingerprint, PriorCatalog, PriorSourceMeta, PriorSourceRef, TargetDesign,
};
use antecedent::scientific::ScientificQuantity;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use serde::Deserialize;

use crate::{detach_catch, value_err, with_reason_code};

/// The `kind` of the Python `ExportedArtifact` of an effect-constancy result
/// (`antecedent.effect_constancy`).
const FAMILY_KIND: &str = "effect_constancy_v1";
/// The `kind` of the Python `ExportedArtifact` of a causal posterior, which a prior source holds
/// (`_posterior_artifact.py`).
const POSTERIOR_KIND: &str = "causal_posterior";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SourceWire {
    meta: PriorSourceMeta,
    artifact: Option<Vec<u8>>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TargetWire {
    estimand: EstimandFingerprint,
    variables: Vec<String>,
    tags: BTreeMap<String, String>,
    allow_unidentified: bool,
}
#[derive(Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
enum ReviewWire {
    Transport {
        left: String,
        right: String,
    },
    Prior {
        sources: Vec<SourceWire>,
        target: TargetWire,
        target_partition: String,
        bindings: Vec<PriorPartitionBinding>,
    },
    Policy {
        contract: serde_json::Value,
        effect: ScientificQuantityWire,
    },
}
fn invalid(message: impl std::fmt::Display) -> PyErr {
    with_reason_code(
        value_err(format!("effect_constancy_consumer.invalid_request: {message}")),
        antecedent::reason::reason_code!("invalid_argument"),
    )
}

fn refusal(e: ConstancyConsumerError) -> PyErr {
    with_reason_code(value_err(e.to_string()), e.code)
}

enum Program {
    Transport(PreparedConstancyReview<TransportConstancyDiagnostic>),
    Prior(PreparedConstancyReview<ConstancyPriorRanking>),
    Policy(PreparedConstancyReview<ConstancyPolicyReview>),
}

#[pyclass(name = "PreparedEffectConstancyReview", module = "antecedent._native", frozen)]
struct PreparedReview(Program);

fn transport_json(out: TransportConstancyDiagnostic) -> PyResult<String> {
    let value = {
        let c = out.contrast;
        serde_json::json!({"evidence": out.evidence, "separate_transport_identification_required": out.separate_transport_identification_required, "contrast": {"left": c.left, "right": c.right, "difference": c.difference, "standard_error": c.standard_error, "z": c.z, "p_value": c.p_value, "p_holm": c.p_holm, "rejected": c.rejected}})
    };
    serde_json::to_string(&value).map_err(invalid)
}

fn prior_json(out: ConstancyPriorRanking) -> PyResult<String> {
    let value = serde_json::to_value(out).map_err(invalid)?;
    serde_json::to_string(&value).map_err(invalid)
}

fn policy_json(out: ConstancyPolicyReview) -> PyResult<String> {
    let value = {
        let partitions = out.partitions.into_iter().map(|p| {
                    let result = mean_result_to_json(&p.result, &p.source).map_err(invalid)?;
                    let mut result =
                        serde_json::from_str::<serde_json::Value>(&result).map_err(invalid)?;
                    result["standing"] = p.result.standing().as_str().into();
                    result["statement"] = p.result.statement().into();
                    Ok(serde_json::json!({"label": p.label, "coordinate": p.coordinate, "mean": p.source.means[0], "result": result}))
                }).collect::<PyResult<Vec<_>>>()?;
        serde_json::json!({"evidence": out.evidence, "partitions": partitions, "common_leaders": out.common_leaders, "generalization_guarantee": out.generalization_guarantee})
    };
    serde_json::to_string(&value).map_err(invalid)
}

#[pymethods]
impl PreparedReview {
    fn run(&self, py: Python<'_>) -> PyResult<String> {
        let ctx = crate::execution_api::context(0);
        detach_catch(py, || match &self.0 {
            Program::Transport(p) => transport_json(p.run(&ctx).map_err(refusal)?),
            Program::Prior(p) => prior_json(p.run(&ctx).map_err(refusal)?),
            Program::Policy(p) => policy_json(p.run(&ctx).map_err(refusal)?),
        })
    }
}

fn read(
    py: Python<'_>,
    artifact: &Bound<'_, PyBytes>,
    identity_json: &str,
    request_json: &str,
) -> PyResult<(ConstancyConsumers, ReviewWire)> {
    crate::bridge::check_declared_len(artifact.as_bytes().len(), "effect constancy artifact")?;
    crate::bridge::check_declared_size(request_json, "review request")?;
    crate::bridge::check_declared_size(identity_json, "expected identity")?;
    let expected: EffectConstancyIdentity =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(identity_json)?)
            .map_err(invalid)?;
    let request: ReviewWire =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(request_json)?)
            .map_err(invalid)?;
    let bytes = crate::bridge::family_input(artifact.as_bytes(), FAMILY_KIND)?;
    detach_catch(py, move || {
        let consumer = ConstancyConsumers::consume(&bytes, &expected)
            .map_err(|error| with_reason_code(value_err(error.to_string()), error.code))?;

        Ok((consumer, request))
    })
}

fn catalog(sources: Vec<SourceWire>, target: TargetWire) -> PyResult<(PriorCatalog, TargetDesign)> {
    // Catalog and binding counts are bounded by the request size admitted above.
    for source in &sources {
        if let Some(artifact) = &source.artifact {
            crate::bridge::check_declared_len(artifact.len(), "prior catalog source")?;
        }
    }
    let catalog = PriorCatalog::from_sources(
        sources
            .into_iter()
            .map(|s| match s.artifact {
                Some(bytes) => {
                    let family = crate::bridge::family_input(&bytes, POSTERIOR_KIND)?;
                    Ok(PriorSourceRef::with_bytes(s.meta, family))
                }
                None => Ok(PriorSourceRef::from_meta(s.meta)),
            })
            .collect::<PyResult<Vec<_>>>()?,
    );
    let target = TargetDesign {
        estimand: target.estimand,
        variables: target.variables.into_iter().collect(),
        tags: target.tags,
        allow_unidentified: target.allow_unidentified,
    };
    Ok((catalog, target))
}

fn policy(
    contract: serde_json::Value,
    effect: ScientificQuantityWire,
) -> PyResult<(antecedent::analysis::inverse_query::DecisionContract, ScientificQuantity)> {
    let effect = ScientificQuantity::try_from(effect).map_err(|e| invalid(format!("{e:?}")))?;
    let contract = contract_from_json_within(
        &contract.to_string(),
        &crate::transport_common::execution_context(0, None, None),
    )
    .map_err(invalid)?;
    Ok((contract, effect))
}

/// Verify the original evidence once, retaining a published review program.
#[pyfunction]
fn prepare_effect_constancy_review(
    py: Python<'_>,
    artifact: &Bound<'_, PyBytes>,
    identity_json: &str,
    request_json: &str,
) -> PyResult<PreparedReview> {
    let (consumer, request) = read(py, artifact, identity_json, request_json)?;
    let ctx = crate::execution_api::context(0);
    detach_catch(py, move || {
        let program = match request {
            ReviewWire::Transport { left, right } => Program::Transport(
                consumer.prepare_transport_diagnostic(left, right, &ctx).map_err(crate::py_err)?,
            ),
            ReviewWire::Prior { sources, target, target_partition, bindings } => {
                let (catalog, target) = catalog(sources, target)?;
                Program::Prior(
                    consumer
                        .prepare_prior_ranking(catalog, target, target_partition, bindings, &ctx)
                        .map_err(crate::py_err)?,
                )
            }
            ReviewWire::Policy { contract, effect } => {
                let (contract, effect) = policy(contract, effect)?;
                Program::Policy(
                    consumer
                        .prepare_policy_review(contract, effect, &ctx)
                        .map_err(crate::py_err)?,
                )
            }
        };
        Ok(PreparedReview(program))
    })
}

/// Recompute source evidence and invoke its explicitly declared downstream consumer.
#[pyfunction]
fn review_effect_constancy(
    py: Python<'_>,
    artifact: &Bound<'_, PyBytes>,
    identity_json: &str,
    request_json: &str,
) -> PyResult<String> {
    let (consumer, request) = read(py, artifact, identity_json, request_json)?;
    detach_catch(py, move || match request {
        ReviewWire::Transport { left, right } => {
            transport_json(consumer.transport_diagnostic(&left, &right).map_err(refusal)?)
        }
        ReviewWire::Prior { sources, target, target_partition, bindings } => {
            let (catalog, target) = catalog(sources, target)?;
            prior_json(
                consumer
                    .rank_prior_sources(&catalog, &target, &target_partition, &bindings)
                    .map_err(refusal)?,
            )
        }
        ReviewWire::Policy { contract, effect } => {
            let (contract, effect) = policy(contract, effect)?;
            policy_json(consumer.policy_review(&contract, &effect).map_err(refusal)?)
        }
    })
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PreparedReview>()?;
    module.add_function(wrap_pyfunction!(prepare_effect_constancy_review, module)?)?;
    module.add_function(wrap_pyfunction!(review_effect_constancy, module)?)
}
