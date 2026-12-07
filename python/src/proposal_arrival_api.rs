//! Actual bounded proposal-arrival point estimation and raw-provider artifact replay.
// SPDX-License-Identifier: MIT OR Apache-2.0
use crate::{detach_catch, value_err, value_err_code, with_reason_code};
use antecedent::analysis::proposal_arrival::{ArrivalArtifact, ArrivalRequest, MAX_ARRIVAL_BYTES};
use antecedent::io::IoError;
use antecedent::reason::reason_code;
use pyo3::prelude::*;
fn failure(e: IoError) -> PyErr {
    match e {
        IoError::Refused { code, message } => value_err_code(code, message),
        other => crate::serialization_err(other.to_string()),
    }
}
fn invalid(e: serde_json::Error) -> PyErr {
    with_reason_code(
        value_err(format!("proposal_arrival.invalid_request: {e}")),
        reason_code!("invalid_argument"),
    )
}
fn report(a: &ArrivalArtifact) -> PyResult<String> {
    serde_json::to_string(&serde_json::json!({"identity":a.identity,"result":a.result}))
        .map_err(|e| crate::serialization_err(e.to_string()))
}
fn preserved_catalog(
    catalog: &Bound<'_, PyAny>,
    graph: &crate::graphs::Admg,
    repair: &[u8],
) -> PyResult<antecedent::query::EvidenceCatalog> {
    if graph.names.len() > 12 {
        return Err(with_reason_code(
            value_err(antecedent::reason::reason_details::proposal_arrival::BOUNDS_EXCEEDED),
            reason_code!("route_not_supported"),
        ));
    }
    for (field, maximum) in [("environments", 64), ("regimes", 128), ("bindings", 128)] {
        if catalog.getattr(field)?.len()? > maximum {
            return Err(with_reason_code(
                value_err(antecedent::reason::reason_details::proposal_arrival::BOUNDS_EXCEEDED),
                reason_code!("route_not_supported"),
            ));
        }
    }
    for env in catalog.getattr("environments")?.try_iter()? {
        if env?.getattr("variables")?.len()? > 12 {
            return Err(with_reason_code(
                value_err(antecedent::reason::reason_details::proposal_arrival::BOUNDS_EXCEEDED),
                reason_code!("route_not_supported"),
            ));
        }
    }
    let mut parsed = crate::transport_interference_api::parse_catalog(catalog, graph)?;
    // Public catalogs canonically sort labels; preserve the original artifact's numeric IDs
    // when a new label sorts before an existing label.
    let original =
        antecedent::analysis::repair::RepairReportArtifact::from_bytes(repair).map_err(|e| {
            with_reason_code(
                value_err(format!("proposal_arrival.original_consumer_refused: {e}")),
                reason_code!("invalid_argument"),
            )
        })?;
    if original.premises.family == "hedge" && original.data.catalog.is_none() {
        return Ok(parsed);
    }
    let base = original
        .data
        .catalog
        .as_ref()
        .ok_or_else(|| {
            with_reason_code(
                value_err(
                    antecedent::reason::reason_details::proposal_arrival::BASE_CATALOG_MISSING,
                ),
                reason_code!("invalid_argument"),
            )
        })?
        .to_catalog()
        .map_err(failure)?;
    let mut next = base.regimes.iter().map(|r| r.id.raw()).max().map_or(0, |r| r.saturating_add(1));
    let remap: std::collections::BTreeMap<_, _> = parsed
        .regimes
        .iter()
        .map(|r| {
            let id = base
                .regimes
                .iter()
                .find(|b| b.population == r.population && b.label == r.label)
                .map_or_else(
                    || {
                        let id = antecedent::schema::RegimeId::from_raw(next);
                        next = next.saturating_add(1);
                        id
                    },
                    |b| b.id,
                );
            (r.id, id)
        })
        .collect();
    for r in std::sync::Arc::make_mut(&mut parsed.regimes) {
        r.id = remap[&r.id];
    }
    for b in std::sync::Arc::make_mut(&mut parsed.bindings) {
        b.regime = remap[&b.regime];
    }
    Ok(parsed)
}
fn inspect_law_inputs(sources: [&Bound<'_, PyAny>; 2]) -> PyResult<()> {
    for laws in sources {
        if crate::recalc_bounds::sequence_len(
            laws,
            antecedent::reason::reason_details::proposal_arrival::INVALID_REQUEST,
        )? > 64
        {
            return Err(with_reason_code(
                value_err(antecedent::reason::reason_details::proposal_arrival::BOUNDS_EXCEEDED),
                reason_code!("route_not_supported"),
            ));
        }
        for i in 0..laws.len()? {
            let law = laws.get_item(i)?;
            for name in ["probabilities", "empirical_counts"] {
                let values = law.getattr(name)?;
                if !values.is_none() && values.len()? > 65_536 {
                    return Err(with_reason_code(
                        value_err(
                            antecedent::reason::reason_details::proposal_arrival::BOUNDS_EXCEEDED,
                        ),
                        reason_code!("route_not_supported"),
                    ));
                }
            }
            let axes = law.getattr("axes")?;
            if axes.len()? > 12 {
                return Err(with_reason_code(
                    value_err(
                        antecedent::reason::reason_details::proposal_arrival::BOUNDS_EXCEEDED,
                    ),
                    reason_code!("route_not_supported"),
                ));
            }
            for axis in axes.try_iter()? {
                if axis?.get_item(1)?.len()? > 65_536 {
                    return Err(with_reason_code(
                        value_err(
                            antecedent::reason::reason_details::proposal_arrival::BOUNDS_EXCEEDED,
                        ),
                        reason_code!("route_not_supported"),
                    ));
                }
            }
        }
    }
    Ok(())
}
#[pyfunction]
#[allow(clippy::too_many_arguments)] // Original artifacts and raw typed providers are independent inputs.
fn estimate_proposal_arrival(
    py: Python<'_>,
    graph: &crate::graphs::Admg,
    catalog: &Bound<'_, PyAny>,
    base_laws: &Bound<'_, PyAny>,
    arrived_laws: &Bound<'_, PyAny>,
    repair: &[u8],
    ranking: &[u8],
    request_json: &str,
    seed: u64,
) -> PyResult<(String, Vec<u8>)> {
    if repair.len() > 8 * 1024 * 1024
        || ranking.len() > 8 * 1024 * 1024
        || request_json.len() > 8 * 1024 * 1024
    {
        return Err(with_reason_code(
            value_err(antecedent::reason::reason_details::proposal_arrival::BOUNDS_EXCEEDED),
            reason_code!("route_not_supported"),
        ));
    }
    let mut request: ArrivalRequest = serde_json::from_str(request_json).map_err(invalid)?;
    if !request.repair_artifact.is_empty() || !request.ranking_artifact.is_empty() {
        return Err(with_reason_code(
            value_err(
                antecedent::reason::reason_details::proposal_arrival::DUPLICATE_ORIGINAL_ARTIFACTS,
            ),
            reason_code!("invalid_argument"),
        ));
    }
    let (names, repair_body) = crate::transport_common::unframe_named_artifact(
        crate::repair_api::REPAIR_PREFIX,
        repair,
        "repair",
    )?;
    let stored = antecedent::analysis::repair::RepairReportArtifact::from_bytes(&repair_body)
        .map_err(|e| value_err(format!("proposal_arrival.original_consumer_refused: {e}")))?;
    crate::repair_api::check_schema_names(&stored, &names)?;
    if names != graph.names {
        return Err(with_reason_code(
            value_err(
                "proposal_arrival.original_consumer_refused: repair coordinate names differ from the supplied graph",
            ),
            reason_code!("invalid_argument"),
        ));
    }
    let parsed = preserved_catalog(catalog, graph, &repair_body)?;
    inspect_law_inputs([base_laws, arrived_laws])?;
    let parse_laws = |laws: &Bound<'_, PyAny>| -> PyResult<Vec<antecedent::io::ExactLawWire>> {
        laws.try_iter()?
            .map(|law| {
                let parsed = crate::transport_common::parse_law_table(
                    &law?,
                    &parsed,
                    graph,
                    crate::transport_common::RegimeCheck::Strict,
                )
                .map_err(|error| {
                    with_reason_code(
                        value_err(format!("proposal_arrival.original_consumer_refused: {error}")),
                        reason_code!("invalid_argument"),
                    )
                })?;
                Ok(antecedent::io::ExactLawWire::from_law(&parsed))
            })
            .collect()
    };
    request.catalog =
        antecedent::io::transport_catalog_wire::EvidenceCatalogWire::from_catalog(&parsed);
    request.base_laws = parse_laws(base_laws)?;
    request.arrived_laws = parse_laws(arrived_laws)?;
    request.repair_artifact = repair_body;
    request.ranking_artifact = ranking.to_vec();
    let ctx = crate::execution_api::context(seed);
    detach_catch(py, move || {
        let artifact = ArrivalArtifact::produce(request, &ctx).map_err(failure)?;
        Ok((report(&artifact)?, artifact.to_bytes().map_err(failure)?))
    })
}
/// Require the original repair receipt to bind its ordered variable schema.
#[pyfunction]
fn require_arrival_variable_schema(repair: &[u8], graph_names: Vec<String>) -> PyResult<()> {
    if repair.len() > 8 * 1024 * 1024 {
        return Err(value_err("proposal_arrival.bounds_exceeded"));
    }
    let (names, inner) = crate::transport_common::unframe_named_artifact(
        crate::repair_api::REPAIR_PREFIX,
        repair,
        "repair",
    )?;
    let stored = antecedent::analysis::repair::RepairReportArtifact::from_bytes(&inner)
        .map_err(|e| value_err(format!("proposal_arrival.original_consumer_refused: {e}")))?;
    crate::repair_api::check_schema_names(&stored, &names)?;
    if stored.premises.variable_schema.is_none() {
        return Err(with_reason_code(
            value_err("proposal_arrival: original repair has no bound variable schema"),
            reason_code!("route_not_supported"),
        ));
    }
    if names != graph_names {
        return Err(value_err(
            "proposal_arrival: supplied graph differs from bound variable schema",
        ));
    }
    Ok(())
}

#[pyfunction]
fn consume_proposal_arrival(
    py: Python<'_>,
    artifact: &[u8],
    expected_proposal: &str,
    seed: u64,
) -> PyResult<String> {
    if artifact.len() > MAX_ARRIVAL_BYTES {
        return Err(with_reason_code(
            value_err(antecedent::reason::reason_details::proposal_arrival::BOUNDS_EXCEEDED),
            reason_code!("route_not_supported"),
        ));
    }
    let bytes = artifact.to_vec();
    let expected = expected_proposal.to_owned();
    let ctx = crate::execution_api::context(seed);
    detach_catch(py, move || {
        let artifact = ArrivalArtifact::consume(&bytes, &expected, &ctx).map_err(failure)?;
        report(&artifact)
    })
}
fn checked_failure(
    error: antecedent::analysis::checked_arrival_decision::CheckedArrivalError,
) -> PyErr {
    use antecedent::analysis::checked_arrival_decision::CheckedArrivalError;
    match error {
        CheckedArrivalError::Resource => crate::CausalResourceError::new_err(error.to_string()),
        CheckedArrivalError::Cancelled => crate::CausalCancelledError::new_err(error.to_string()),
        CheckedArrivalError::Compiler(error) => crate::py_err(error),
        other => value_err_code(reason_code!("invalid_argument"), other.to_string()),
    }
}

fn checked_result(
    result: &antecedent::design::decision_eval::DecisionResult,
    source: &antecedent::analysis::claim_decision_programs::ContractSource,
) -> PyResult<String> {
    let json = match source {
        antecedent::analysis::claim_decision_programs::ContractSource::Means(means) => {
            antecedent::design::decision_artifact::mean_result_to_json(result, means)
        }
        antecedent::analysis::claim_decision_programs::ContractSource::Law(law) => {
            antecedent::design::decision_artifact::result_to_json(result, law)
        }
    }
    .map_err(|e| crate::serialization_err(e.to_string()))?;
    crate::decision_api::with_outcome(&json, result)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn checked_proposal_arrival_decision(
    py: Python<'_>,
    active: &[u8],
    control: &[u8],
    active_id: &str,
    control_id: &str,
    proposal: &str,
    contract_json: &str,
    seed: u64,
) -> PyResult<(String, Vec<u8>, String)> {
    use antecedent::analysis::checked_arrival_decision::CheckedArrivalDecisionReceipt;
    use antecedent::io::RetainedArtifactIdentity;
    if active.len() > MAX_ARRIVAL_BYTES
        || control.len() > MAX_ARRIVAL_BYTES
        || contract_json.len() > 8 * 1024 * 1024
    {
        return Err(crate::CausalResourceError::new_err("checked arrival input exceeds bounds"));
    }
    let a = RetainedArtifactIdentity::from_hex(active_id).map_err(|e| value_err(e.to_string()))?;
    let c = RetainedArtifactIdentity::from_hex(control_id).map_err(|e| value_err(e.to_string()))?;
    let contract = antecedent::design::decision_artifact::contract_from_json(contract_json)
        .map_err(failure)?;
    let active = active.to_vec();
    let control = control.to_vec();
    let proposal = proposal.to_owned();
    let ctx = crate::execution_api::context(seed);
    detach_catch(py, move || {
        let (receipt, result, source) =
            CheckedArrivalDecisionReceipt::produce_fixed_trial_expecting(
                &active, &control, &a, &c, &proposal, contract, &ctx,
            )
            .map_err(checked_failure)?;
        let antecedent::analysis::claim_decision_programs::ContractSource::Means(means) = &source
        else {
            return Err(value_err("checked arrival did not produce means"));
        };
        let metadata = serde_json::json!({"provider_id": means.provider_id, "snapshot_id": means.snapshot_id, "causal_contract_id": means.causal_contract_id, "rng_id": means.rng_id}).to_string();
        Ok((
            checked_result(&result, &source)?,
            receipt.to_bytes().map_err(checked_failure)?,
            metadata,
        ))
    })
}

#[pyfunction]
fn adaptive_arrival_plan_identity(plan_json: &str) -> PyResult<String> {
    use antecedent::analysis::checked_arrival_decision::AdaptiveArrivalPlanWire;
    if plan_json.len() > 64 * 1024 {
        return Err(crate::CausalResourceError::new_err("arrival plan exceeds bounds"));
    }
    let plan: AdaptiveArrivalPlanWire = serde_json::from_str(plan_json).map_err(invalid)?;
    plan.identity().map_err(checked_failure)
}

#[pyfunction]
fn longitudinal_arrival_plan_identity(plan_json: &str) -> PyResult<String> {
    if plan_json.len() > 64 * 1024 {
        return Err(crate::CausalResourceError::new_err("arrival plan exceeds bounds"));
    }
    let plan: antecedent::analysis::longitudinal_arrival_adapter::LongitudinalArrivalPlan =
        serde_json::from_str(plan_json).map_err(invalid)?;
    plan.identity().map_err(value_err)
}

#[pyfunction]
fn replay_longitudinal_episode_ids(
    py: Python<'_>,
    artifact: &[u8],
    retained_id: &str,
    namespace: &str,
    seed: u64,
) -> PyResult<Vec<String>> {
    let retained = antecedent::io::RetainedArtifactIdentity::from_hex(retained_id)
        .map_err(|e| value_err(e.to_string()))?;
    let bytes = artifact.to_vec();
    let namespace = namespace.to_owned();
    let ctx = crate::execution_api::context(seed);
    detach_catch(py, move || {
        antecedent::analysis::longitudinal_arrival_adapter::replay_longitudinal_observation_ids_expecting(
            &bytes, &retained, &namespace, &ctx,
        )
        .map_err(value_err)
    })
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn checked_longitudinal_proposal_arrival_decision(
    py: Python<'_>,
    repair: &[u8],
    ranking: &[u8],
    artifact: &[u8],
    delivery_json: &str,
    proposal: &str,
    contract_json: &str,
    seed: u64,
) -> PyResult<(String, Vec<u8>, String)> {
    use antecedent::analysis::checked_arrival_decision::{
        CheckedArrivalDecisionReceipt, LongitudinalArrivalRequest,
    };
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Delivery {
        candidate_id: String,
        plan: antecedent::analysis::longitudinal_arrival_adapter::LongitudinalArrivalPlan,
        retained_artifact_identity: String,
    }
    if [repair.len(), ranking.len(), contract_json.len()].into_iter().any(|n| n > 8 * 1024 * 1024)
        || artifact.len() > MAX_ARRIVAL_BYTES
        || delivery_json.len() > 128 * 1024
    {
        return Err(crate::CausalResourceError::new_err("checked arrival input exceeds bounds"));
    }
    let (names, repair_artifact) = crate::transport_common::unframe_named_artifact(
        crate::repair_api::REPAIR_PREFIX,
        repair,
        "repair",
    )?;
    let stored = antecedent::analysis::repair::RepairReportArtifact::from_bytes(&repair_artifact)
        .map_err(|e| value_err(e.to_string()))?;
    crate::repair_api::check_schema_names(&stored, &names)?;
    let delivery: Delivery = serde_json::from_str(delivery_json).map_err(invalid)?;
    let contract = antecedent::design::decision_artifact::contract_from_json(contract_json)
        .map_err(failure)?;
    let request = LongitudinalArrivalRequest {
        repair_artifact,
        ranking_artifact: ranking.to_vec(),
        candidate_id: delivery.candidate_id,
        plan: delivery.plan,
        artifact: artifact.to_vec(),
        retained_artifact_identity: delivery.retained_artifact_identity,
    };
    let proposal = proposal.to_owned();
    let ctx = crate::execution_api::context(seed);
    detach_catch(py, move || {
        let (receipt, result, source) =
            CheckedArrivalDecisionReceipt::produce_longitudinal_expecting(
                request, &proposal, contract, &ctx,
            )
            .map_err(checked_failure)?;
        let (_, evidence) = receipt.replayed_inputs().map_err(checked_failure)?;
        Ok((
            checked_result(&result, &source)?,
            receipt.to_bytes().map_err(checked_failure)?,
            replay_metadata(&source, evidence)?,
        ))
    })
}

fn replay_metadata(
    source: &antecedent::analysis::claim_decision_programs::ContractSource,
    evidence: [String; 2],
) -> PyResult<String> {
    let antecedent::analysis::claim_decision_programs::ContractSource::Means(means) = source else {
        let antecedent::analysis::claim_decision_programs::ContractSource::Law(law) = source else {
            unreachable!()
        };
        let bytes = law
            .to_bytes("checked-longitudinal-arrival")
            .map_err(|e| crate::serialization_err(e.to_string()))?;
        return Ok(serde_json::json!({"law_bytes": bytes, "identity": law.metadata().identity, "evidence": evidence}).to_string());
    };
    let coordinates: Vec<_> = means
        .coordinates
        .iter()
        .map(antecedent::io::quantity_wire::ScientificQuantityWire::from)
        .collect();
    Ok(serde_json::json!({"coordinates": coordinates, "means": means.means,
        "provider_id": means.provider_id, "snapshot_id": means.snapshot_id,
        "causal_contract_id": means.causal_contract_id, "rng_id": means.rng_id,
        "evidence": evidence})
    .to_string())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn checked_adaptive_proposal_arrival_decision(
    py: Python<'_>,
    repair: &[u8],
    ranking: &[u8],
    artifact: &[u8],
    delivery_json: &str,
    proposal: &str,
    contract_json: &str,
    seed: u64,
) -> PyResult<(String, Vec<u8>, String)> {
    use antecedent::analysis::checked_arrival_decision::{
        AdaptiveArrivalPlanWire, AdaptiveArrivalRequest, CheckedArrivalDecisionReceipt,
    };
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Delivery {
        candidate_id: String,
        plan: AdaptiveArrivalPlanWire,
        retained_artifact_identity: String,
        monitoring_identity: String,
        source_identity: String,
    }
    if [repair.len(), ranking.len(), contract_json.len()].into_iter().any(|n| n > 8 * 1024 * 1024)
        || artifact.len() > MAX_ARRIVAL_BYTES
        || delivery_json.len() > 128 * 1024
    {
        return Err(crate::CausalResourceError::new_err("checked arrival input exceeds bounds"));
    }
    let (names, repair_artifact) = crate::transport_common::unframe_named_artifact(
        crate::repair_api::REPAIR_PREFIX,
        repair,
        "repair",
    )?;
    let stored = antecedent::analysis::repair::RepairReportArtifact::from_bytes(&repair_artifact)
        .map_err(|error| value_err(error.to_string()))?;
    crate::repair_api::check_schema_names(&stored, &names)?;
    let delivery: Delivery = serde_json::from_str(delivery_json).map_err(invalid)?;
    let contract = antecedent::design::decision_artifact::contract_from_json(contract_json)
        .map_err(failure)?;
    let request = AdaptiveArrivalRequest {
        repair_artifact,
        ranking_artifact: ranking.to_vec(),
        candidate_id: delivery.candidate_id,
        plan: delivery.plan,
        artifact: artifact.to_vec(),
        retained_artifact_identity: delivery.retained_artifact_identity,
        monitoring_identity: delivery.monitoring_identity,
        source_identity: delivery.source_identity,
    };
    let proposal = proposal.to_owned();
    let ctx = crate::execution_api::context(seed);
    detach_catch(py, move || {
        let (receipt, result, source) = CheckedArrivalDecisionReceipt::produce_adaptive_expecting(
            request, &proposal, contract, &ctx,
        )
        .map_err(checked_failure)?;
        let (_, evidence) = receipt.replayed_inputs().map_err(checked_failure)?;
        Ok((
            checked_result(&result, &source)?,
            receipt.to_bytes().map_err(checked_failure)?,
            replay_metadata(&source, evidence)?,
        ))
    })
}

#[pyfunction]
fn adaptive_choice_plan_identity(plan_json: &str) -> PyResult<String> {
    if plan_json.len() > 256 * 1024 {
        return Err(crate::CausalResourceError::new_err("choice plan exceeds bounds"));
    }
    let plan: antecedent::analysis::adaptive_choice_arrival::AdaptiveChoicePlan =
        serde_json::from_str(plan_json).map_err(invalid)?;
    plan.identity().map_err(value_err)
}

#[pyfunction]
fn replay_adaptive_choice_observation_ids(
    py: Python<'_>,
    artifact: &[u8],
    retained_id: &str,
    plan_json: &str,
    seed: u64,
) -> PyResult<Vec<String>> {
    if plan_json.len() > 256 * 1024 || artifact.len() > MAX_ARRIVAL_BYTES {
        return Err(crate::CausalResourceError::new_err("choice log exceeds bounds"));
    }
    let plan: antecedent::analysis::adaptive_choice_arrival::AdaptiveChoicePlan =
        serde_json::from_str(plan_json).map_err(invalid)?;
    let retained = antecedent::io::RetainedArtifactIdentity::from_hex(retained_id)
        .map_err(|e| value_err(e.to_string()))?;
    let bytes = artifact.to_vec();
    let ctx = crate::execution_api::context(seed);
    detach_catch(py, move || {
        antecedent::analysis::adaptive_choice_arrival::replay_adaptive_choice_observation_ids_expecting(
            &bytes, &retained, &plan, &ctx,
        )
        .map_err(value_err)
    })
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn checked_adaptive_choice_proposal_arrival_decision(
    py: Python<'_>,
    repair: &[u8],
    ranking: &[u8],
    artifact: &[u8],
    delivery_json: &str,
    proposal: &str,
    contract_json: &str,
    seed: u64,
) -> PyResult<(String, Vec<u8>, String)> {
    use antecedent::analysis::checked_arrival_decision::{
        AdaptiveChoiceArrivalRequest, CheckedArrivalDecisionReceipt,
    };
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Delivery {
        candidate_id: String,
        plan: antecedent::analysis::adaptive_choice_arrival::AdaptiveChoicePlan,
        retained_artifact_identity: String,
    }
    if [repair.len(), ranking.len(), contract_json.len()].into_iter().any(|n| n > 8 * 1024 * 1024)
        || artifact.len() > antecedent::analysis::adaptive_choice_arrival::MAX_CHOICE_LOG_BYTES
        || delivery_json.len() > 512 * 1024
    {
        return Err(crate::CausalResourceError::new_err("checked arrival input exceeds bounds"));
    }
    let (names, repair_artifact) = crate::transport_common::unframe_named_artifact(
        crate::repair_api::REPAIR_PREFIX,
        repair,
        "repair",
    )?;
    let stored = antecedent::analysis::repair::RepairReportArtifact::from_bytes(&repair_artifact)
        .map_err(|error| value_err(error.to_string()))?;
    crate::repair_api::check_schema_names(&stored, &names)?;
    let delivery: Delivery = serde_json::from_str(delivery_json).map_err(invalid)?;
    let contract = antecedent::design::decision_artifact::contract_from_json(contract_json)
        .map_err(failure)?;
    let request = AdaptiveChoiceArrivalRequest {
        repair_artifact,
        ranking_artifact: ranking.to_vec(),
        candidate_id: delivery.candidate_id,
        plan: delivery.plan,
        artifact: artifact.to_vec(),
        retained_artifact_identity: delivery.retained_artifact_identity,
    };
    let proposal = proposal.to_owned();
    let ctx = crate::execution_api::context(seed);
    detach_catch(py, move || {
        let (receipt, result, source) =
            CheckedArrivalDecisionReceipt::produce_adaptive_choice_expecting(
                request, &proposal, contract, &ctx,
            )
            .map_err(checked_failure)?;
        let (_, evidence) = receipt.replayed_inputs().map_err(checked_failure)?;
        Ok((
            checked_result(&result, &source)?,
            receipt.to_bytes().map_err(checked_failure)?,
            replay_metadata(&source, evidence)?,
        ))
    })
}

#[pyfunction]
fn consume_checked_proposal_arrival_decision(
    py: Python<'_>,
    artifact: &[u8],
    retained_id: &str,
    proposal: &str,
    seed: u64,
) -> PyResult<(String, String, String)> {
    use antecedent::analysis::checked_arrival_decision::CheckedArrivalDecisionReceipt;
    use antecedent::io::RetainedArtifactIdentity;
    if artifact.len() > 2 * MAX_ARRIVAL_BYTES + 8 * 1024 * 1024 {
        return Err(crate::CausalResourceError::new_err("checked arrival receipt exceeds bounds"));
    }
    let id =
        RetainedArtifactIdentity::from_hex(retained_id).map_err(|e| value_err(e.to_string()))?;
    let bytes = artifact.to_vec();
    let proposal = proposal.to_owned();
    let ctx = crate::execution_api::context(seed);
    detach_catch(py, move || {
        let (receipt, result, source) =
            CheckedArrivalDecisionReceipt::consume_expecting(&bytes, &id, &proposal, &ctx)
                .map_err(checked_failure)?;
        let (contract, evidence) = receipt.replayed_inputs().map_err(checked_failure)?;
        let metadata = replay_metadata(&source, evidence)?;
        let contract = antecedent::design::decision_artifact::contract_to_json(&contract)
            .map_err(|e| crate::serialization_err(e.to_string()))?;
        Ok((checked_result(&result, &source)?, contract, metadata))
    })
}
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(replay_longitudinal_episode_ids, m)?)?;
    m.add_function(wrap_pyfunction!(longitudinal_arrival_plan_identity, m)?)?;
    m.add_function(wrap_pyfunction!(checked_longitudinal_proposal_arrival_decision, m)?)?;
    m.add_function(wrap_pyfunction!(adaptive_arrival_plan_identity, m)?)?;
    m.add_function(wrap_pyfunction!(checked_adaptive_proposal_arrival_decision, m)?)?;
    m.add_function(wrap_pyfunction!(adaptive_choice_plan_identity, m)?)?;
    m.add_function(wrap_pyfunction!(replay_adaptive_choice_observation_ids, m)?)?;
    m.add_function(wrap_pyfunction!(checked_adaptive_choice_proposal_arrival_decision, m)?)?;
    m.add_function(wrap_pyfunction!(checked_proposal_arrival_decision, m)?)?;
    m.add_function(wrap_pyfunction!(consume_checked_proposal_arrival_decision, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_proposal_arrival, m)?)?;
    m.add_function(wrap_pyfunction!(consume_proposal_arrival, m)?)?;
    m.add_function(wrap_pyfunction!(require_arrival_variable_schema, m)?)?;
    Ok(())
}
