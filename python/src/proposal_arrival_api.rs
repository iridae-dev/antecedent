//! Actual bounded proposal-arrival point estimation and raw-provider artifact replay.
// SPDX-License-Identifier: MIT OR Apache-2.0
use crate::{detach_catch, value_err, value_err_code, with_reason_code};
use antecedent::analysis::proposal_arrival::{ArrivalArtifact, ArrivalRequest};
use antecedent::io::IoError;
use antecedent::reason::reason_code;
use pyo3::prelude::*;
/// Admit the byte sizes of a call's declared inputs against the memory limit of its execution
/// context before any of them is copied or parsed.
fn admit_bytes(sizes: &[usize], seed: u64) -> PyResult<()> {
    let total = sizes.iter().fold(0_u64, |sum, n| sum.saturating_add(*n as u64));
    crate::recalc_bounds::check_values(Some(0), total, &crate::execution_api::context(seed))
}
/// The `kind` of the Python `ExportedArtifact` an arrival result and a checked arrival receipt
/// are exported as (`antecedent.proposal_arrival`): their encodings are version-only CBOR.
const RESULT_KIND: &str = "unregistered_cbor";
/// The `kind` of the Python `ExportedArtifact` a design ranking is exported as (`design/ranking.py`).
const RANKING_KIND: &str = "design_ranking_v1";
/// The `kind` of a joint-distribution container (`JointDistributionArtifact.export`).
const JOINT_DISTRIBUTION_KIND: &str = "joint_distribution_v1";

/// A saved artifact the caller retained by the identity of the container it holds, as the family
/// reader takes it with the identity its replay is retained under.
///
/// The container is bound to `retained` first, then opened under `kind` (the container's own
/// declared kind when `kind` is `None`, as a delivered study artifact is of any family). Bytes
/// that are no container, when no `kind` is named, are read as they are under `retained`.
fn bound_family(
    artifact: &[u8],
    retained: &str,
    kind: Option<&str>,
) -> PyResult<(Vec<u8>, String)> {
    use antecedent::io::RetainedArtifactIdentity;
    let identity =
        RetainedArtifactIdentity::from_hex(retained).map_err(|e| value_err(e.to_string()))?;
    let kind = match kind {
        Some(kind) => kind.to_owned(),
        None => match antecedent::io::compiled_study::family_artifact_kind(artifact) {
            Some(kind) => kind,
            None => return Ok((artifact.to_vec(), retained.to_owned())),
        },
    };
    antecedent::io::bind_retained_artifact(artifact, &identity).map_err(failure)?;
    let family = crate::bridge::family_input(artifact, &kind)?;
    let family_identity = RetainedArtifactIdentity::of_bytes(&family).to_hex();
    Ok((family, family_identity))
}
/// An arrival encoding as the study container holding it, with the identity the family retains.
fn sealed(bytes: Vec<u8>, identity: &serde_json::Value) -> PyResult<Vec<u8>> {
    crate::bridge::family_output(RESULT_KIND, identity, &bytes)
}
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
    ctx: &antecedent::prelude::ExecutionContext,
) -> PyResult<antecedent::query::EvidenceCatalog> {
    // The catalog is admitted against the call's memory budget before it is parsed: each entry
    // at the size of the record the parse builds, held twice (the parsed catalog and its wire).
    use antecedent::query::{Environment, EvidenceRegime, RegimeBinding, VariableCoordinate};
    let count = |holder: &Bound<'_, PyAny>, field: &str| -> PyResult<u64> {
        Ok(u64::try_from(holder.getattr(field)?.len()?).unwrap_or(u64::MAX))
    };
    let size = |bytes: usize| u64::try_from(bytes).unwrap_or(u64::MAX);
    let mut bytes = count(catalog, "environments")?
        .saturating_mul(size(std::mem::size_of::<Environment>()))
        .saturating_add(
            count(catalog, "regimes")?.saturating_mul(size(std::mem::size_of::<EvidenceRegime>())),
        )
        .saturating_add(
            count(catalog, "bindings")?.saturating_mul(size(std::mem::size_of::<RegimeBinding>())),
        );
    for env in catalog.getattr("environments")?.try_iter()? {
        bytes = bytes.saturating_add(
            count(&env?, "variables")?
                .saturating_mul(size(std::mem::size_of::<VariableCoordinate>())),
        );
    }
    crate::recalc_bounds::check_values(Some(0), bytes.saturating_mul(2), ctx)?;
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
/// Admit the caller's law tables against the call's memory budget before they are copied.
fn inspect_law_inputs(
    sources: [&Bound<'_, PyAny>; 2],
    ctx: &antecedent::prelude::ExecutionContext,
) -> PyResult<()> {
    let mut values = 0_usize;
    for laws in sources {
        let count = crate::recalc_bounds::sequence_len(
            laws,
            antecedent::reason::reason_details::proposal_arrival::INVALID_REQUEST,
        )?;
        for i in 0..count {
            let law = laws.get_item(i)?;
            for name in ["probabilities", "empirical_counts"] {
                let table = law.getattr(name)?;
                if !table.is_none() {
                    values = values.saturating_add(table.len()?);
                }
            }
            for axis in law.getattr("axes")?.try_iter()? {
                values = values.saturating_add(axis?.get_item(1)?.len()?);
            }
        }
    }
    crate::recalc_bounds::check_values(Some(values), 0, ctx)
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
    let ctx = crate::execution_api::context(seed);
    let mut request: ArrivalRequest =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(request_json)?)
            .map_err(invalid)?;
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
            value_err(format!(
                "{}: repair coordinate names differ from the supplied graph",
                antecedent::reason::reason_details::proposal_arrival::ORIGINAL_CONSUMER_REFUSED
            )),
            reason_code!("invalid_argument"),
        ));
    }
    let parsed = preserved_catalog(catalog, graph, &repair_body, &ctx)?;
    inspect_law_inputs([base_laws, arrived_laws], &ctx)?;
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
    request.ranking_artifact = crate::bridge::family_input(ranking, RANKING_KIND)?;
    detach_catch(py, move || {
        let artifact = ArrivalArtifact::produce(request, &ctx).map_err(failure)?;
        let bytes = artifact.to_bytes().map_err(failure)?;
        Ok((report(&artifact)?, sealed(bytes, &serde_json::json!(artifact.identity))?))
    })
}
/// Require the original repair receipt to bind its ordered variable schema.
#[pyfunction]
fn require_arrival_variable_schema(repair: &[u8], graph_names: Vec<String>) -> PyResult<()> {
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
    admit_bytes(&[artifact.len()], seed)?;
    let bytes = crate::bridge::family_input(artifact, RESULT_KIND)?;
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
        CheckedArrivalError::Refused { detail, message } => crate::detail_refusal(detail, &message),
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
    admit_bytes(&[contract_json.len(), active.len(), control.len()], seed)?;
    let (active, active_id) = bound_family(active, active_id, Some(RESULT_KIND))?;
    let (control, control_id) = bound_family(control, control_id, Some(RESULT_KIND))?;
    let a = RetainedArtifactIdentity::from_hex(&active_id).map_err(|e| value_err(e.to_string()))?;
    let c =
        RetainedArtifactIdentity::from_hex(&control_id).map_err(|e| value_err(e.to_string()))?;
    let contract = antecedent::design::decision_artifact::contract_from_json_within(
        contract_json,
        &crate::transport_common::execution_context(0, None, None),
    )
    .map_err(failure)?;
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
            sealed(receipt.to_bytes().map_err(checked_failure)?, &serde_json::Value::Null)?,
            metadata,
        ))
    })
}

#[pyfunction]
fn adaptive_arrival_plan_identity(plan_json: &str) -> PyResult<String> {
    use antecedent::analysis::checked_arrival_decision::AdaptiveArrivalPlanWire;
    admit_bytes(&[plan_json.len()], 0)?;
    let plan: AdaptiveArrivalPlanWire =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(plan_json)?).map_err(invalid)?;
    plan.identity().map_err(checked_failure)
}

#[pyfunction]
fn longitudinal_arrival_plan_identity(plan_json: &str) -> PyResult<String> {
    admit_bytes(&[plan_json.len()], 0)?;
    let plan: antecedent::analysis::longitudinal_arrival_adapter::LongitudinalArrivalPlan =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(plan_json)?).map_err(invalid)?;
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
    let (bytes, family_id) = bound_family(artifact, retained_id, None)?;
    let retained = antecedent::io::RetainedArtifactIdentity::from_hex(&family_id)
        .map_err(|e| value_err(e.to_string()))?;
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
    admit_bytes(
        &[repair.len(), ranking.len(), contract_json.len(), delivery_json.len(), artifact.len()],
        seed,
    )?;
    let (names, repair_artifact) = crate::transport_common::unframe_named_artifact(
        crate::repair_api::REPAIR_PREFIX,
        repair,
        "repair",
    )?;
    let stored = antecedent::analysis::repair::RepairReportArtifact::from_bytes(&repair_artifact)
        .map_err(|e| value_err(e.to_string()))?;
    crate::repair_api::check_schema_names(&stored, &names)?;
    let delivery: Delivery =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(delivery_json)?)
            .map_err(invalid)?;
    let ranking_artifact = crate::bridge::family_input(ranking, RANKING_KIND)?;
    let (delivered, delivered_identity) =
        bound_family(artifact, &delivery.retained_artifact_identity, None)?;
    let contract = antecedent::design::decision_artifact::contract_from_json_within(
        contract_json,
        &crate::transport_common::execution_context(0, None, None),
    )
    .map_err(failure)?;
    let request = LongitudinalArrivalRequest {
        repair_artifact,
        ranking_artifact,
        candidate_id: delivery.candidate_id,
        plan: delivery.plan,
        artifact: delivered,
        retained_artifact_identity: delivered_identity,
    };
    let proposal = proposal.to_owned();
    let ctx = crate::execution_api::context(seed);
    detach_catch(py, move || {
        let (receipt, result, source) =
            CheckedArrivalDecisionReceipt::produce_longitudinal_expecting(
                request, &proposal, contract, &ctx,
            )
            .map_err(checked_failure)?;
        let (_, evidence) = receipt
            .replayed_inputs_within(&crate::transport_common::execution_context(0, None, None))
            .map_err(checked_failure)?;
        Ok((
            checked_result(&result, &source)?,
            sealed(receipt.to_bytes().map_err(checked_failure)?, &serde_json::Value::Null)?,
            replay_metadata(&source, evidence, None)?,
        ))
    })
}

fn replay_metadata(
    source: &antecedent::analysis::claim_decision_programs::ContractSource,
    evidence: [String; 2],
    observations: Option<&[String]>,
) -> PyResult<String> {
    let antecedent::analysis::claim_decision_programs::ContractSource::Means(means) = source else {
        let antecedent::analysis::claim_decision_programs::ContractSource::Law(law) = source else {
            unreachable!()
        };
        let bytes = law
            .to_bytes("checked-longitudinal-arrival")
            .map_err(|e| crate::serialization_err(e.to_string()))?;
        // The retained law is a joint-distribution container, as `JointDistributionArtifact.export`
        // writes it, so the replay loads it as one.
        let identity = serde_json::json!(law.metadata().identity);
        let container = crate::bridge::family_output(JOINT_DISTRIBUTION_KIND, &identity, &bytes)?;
        return Ok(serde_json::json!({"law_bytes": container, "identity": law.metadata().identity, "evidence": evidence, "observations": observations}).to_string());
    };
    let coordinates: Vec<_> = means
        .coordinates
        .iter()
        .map(antecedent::io::quantity_wire::ScientificQuantityWire::from)
        .collect();
    Ok(serde_json::json!({"coordinates": coordinates, "means": means.means,
        "provider_id": means.provider_id, "snapshot_id": means.snapshot_id,
        "causal_contract_id": means.causal_contract_id, "rng_id": means.rng_id,
        "evidence": evidence, "observations": observations})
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
    admit_bytes(
        &[repair.len(), ranking.len(), contract_json.len(), delivery_json.len(), artifact.len()],
        seed,
    )?;
    let (names, repair_artifact) = crate::transport_common::unframe_named_artifact(
        crate::repair_api::REPAIR_PREFIX,
        repair,
        "repair",
    )?;
    let stored = antecedent::analysis::repair::RepairReportArtifact::from_bytes(&repair_artifact)
        .map_err(|error| value_err(error.to_string()))?;
    crate::repair_api::check_schema_names(&stored, &names)?;
    let delivery: Delivery =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(delivery_json)?)
            .map_err(invalid)?;
    let ranking_artifact = crate::bridge::family_input(ranking, RANKING_KIND)?;
    let (delivered, delivered_identity) =
        bound_family(artifact, &delivery.retained_artifact_identity, None)?;
    let contract = antecedent::design::decision_artifact::contract_from_json_within(
        contract_json,
        &crate::transport_common::execution_context(0, None, None),
    )
    .map_err(failure)?;
    let request = AdaptiveArrivalRequest {
        repair_artifact,
        ranking_artifact,
        candidate_id: delivery.candidate_id,
        plan: delivery.plan,
        artifact: delivered,
        retained_artifact_identity: delivered_identity,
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
        let (_, evidence) = receipt
            .replayed_inputs_within(&crate::transport_common::execution_context(0, None, None))
            .map_err(checked_failure)?;
        Ok((
            checked_result(&result, &source)?,
            sealed(receipt.to_bytes().map_err(checked_failure)?, &serde_json::Value::Null)?,
            replay_metadata(&source, evidence, None)?,
        ))
    })
}

#[pyfunction]
fn adaptive_choice_plan_identity(plan_json: &str) -> PyResult<String> {
    let plan: antecedent::analysis::adaptive_choice_arrival::AdaptiveChoicePlan =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(plan_json)?).map_err(invalid)?;
    plan.identity().map_err(|error| {
        use antecedent::analysis::adaptive_choice_arrival::AdaptiveChoiceReplayError as Replay;
        match error {
            Replay::Refused { detail, message } => crate::detail_refusal(detail, &message),
            other => crate::detail_refusal(other.detail(), &other.to_string()),
        }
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
    // The inputs are copied below; reserve those bytes from the execution's budget first.
    let ctx = crate::execution_api::context(seed);
    let copy_bytes = [repair.len(), ranking.len(), artifact.len()]
        .into_iter()
        .fold(0u64, |total, n| total.saturating_add(n as u64));
    let copy_hold = ctx
        .acquire_admission(0, copy_bytes)
        .map_err(|e| crate::CausalResourceError::new_err(e.to_string()))?;
    let (names, repair_artifact) = crate::transport_common::unframe_named_artifact(
        crate::repair_api::REPAIR_PREFIX,
        repair,
        "repair",
    )?;
    let stored = antecedent::analysis::repair::RepairReportArtifact::from_bytes(&repair_artifact)
        .map_err(|error| value_err(error.to_string()))?;
    crate::repair_api::check_schema_names(&stored, &names)?;
    let delivery: Delivery =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(delivery_json)?)
            .map_err(invalid)?;
    let ranking_artifact = crate::bridge::family_input(ranking, RANKING_KIND)?;
    let (delivered, delivered_identity) =
        bound_family(artifact, &delivery.retained_artifact_identity, None)?;
    let contract = antecedent::design::decision_artifact::contract_from_json_within(
        contract_json,
        &crate::transport_common::execution_context(0, None, None),
    )
    .map_err(failure)?;
    let request = AdaptiveChoiceArrivalRequest {
        repair_artifact,
        ranking_artifact,
        candidate_id: delivery.candidate_id,
        plan: delivery.plan,
        artifact: delivered,
        retained_artifact_identity: delivered_identity,
    };
    drop(copy_hold);
    let proposal = proposal.to_owned();
    detach_catch(py, move || {
        let (receipt, result, source) =
            CheckedArrivalDecisionReceipt::produce_adaptive_choice_expecting(
                request, &proposal, contract, &ctx,
            )
            .map_err(checked_failure)?;
        let (_, evidence) = receipt
            .replayed_inputs_within(&crate::transport_common::execution_context(0, None, None))
            .map_err(checked_failure)?;
        Ok((
            checked_result(&result, &source)?,
            sealed(receipt.to_bytes().map_err(checked_failure)?, &serde_json::Value::Null)?,
            replay_metadata(&source, evidence, receipt.observation_ids())?,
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
    admit_bytes(&[artifact.len()], seed)?;
    let (bytes, family_identity) = bound_family(artifact, retained_id, Some(RESULT_KIND))?;
    let id = RetainedArtifactIdentity::from_hex(&family_identity)
        .map_err(|e| value_err(e.to_string()))?;
    let proposal = proposal.to_owned();
    let ctx = crate::execution_api::context(seed);
    detach_catch(py, move || {
        let (receipt, result, source) =
            CheckedArrivalDecisionReceipt::consume_expecting(&bytes, &id, &proposal, &ctx)
                .map_err(checked_failure)?;
        let (contract, evidence) = receipt
            .replayed_inputs_within(&crate::transport_common::execution_context(0, None, None))
            .map_err(checked_failure)?;
        let metadata = replay_metadata(&source, evidence, receipt.observation_ids())?;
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
    m.add_function(wrap_pyfunction!(checked_adaptive_choice_proposal_arrival_decision, m)?)?;
    m.add_function(wrap_pyfunction!(checked_proposal_arrival_decision, m)?)?;
    m.add_function(wrap_pyfunction!(consume_checked_proposal_arrival_decision, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_proposal_arrival, m)?)?;
    m.add_function(wrap_pyfunction!(consume_proposal_arrival, m)?)?;
    m.add_function(wrap_pyfunction!(require_arrival_variable_schema, m)?)?;
    Ok(())
}
