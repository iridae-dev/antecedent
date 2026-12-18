//! Python bridge for typed scientific bridges.
//!
//! Python declares a bridge contract and a source claim as JSON; the support
//! checks, the mapping, the identities, the artifact and every refusal are
//! Rust's. A refusal comes back as structured JSON for the Python layer to
//! raise as a typed exception; a malformed declaration is an input error.
//!
//! A bridge of a mean is point-only: no interval, posterior, predictive law or
//! joint law is produced, and a request for one is refused by the library. A
//! bridge of the aligned draws of a posterior or a predictive law derives the same
//! draw table with the bridged column in place of the source column, read as an
//! uncalibrated spread; its interval is published only through the measured-coverage
//! gate.

#[path = "scientific_bridge_image_api.rs"]
mod image_api;

use std::sync::Arc;

use antecedent::contract::bridge::{
    AssumptionKind, BridgeAssumption, BridgeContract, BridgeEndpoint, BridgeKind, BridgeMapping,
    BridgeScope, BridgeSource, BridgedClaim, EstimandBridge, ExposureSetting, MappingUncertainty,
    NonlinearMap, PointPropagation, QuantityClass, SourceMappingDependence,
    TransportabilityPremise, TrialEffectPair, TrialLevelValidation, ValueKind,
    point_propagation_unavailable,
};
use antecedent::contract::{
    ClaimDomains, ClaimEnvelope, ClaimKind, DomainStatus, ReasoningView, SlotAvailability,
};
use antecedent::io::quantity_wire::ScientificQuantityWire;
use antecedent::scientific::{ScientificQuantity, SemanticDigest};
use antecedent::{
    ConsumedScientificBridge, PreparedScientificBridge, PreparedScientificBridgeDistribution,
    ScientificBridgeDistributionResult, ScientificBridgeRefusal, ScientificBridgeResult,
    consume_scientific_bridge_artifact, consume_scientific_bridge_distribution_artifact,
    scientific_bridge_artifact_shape,
};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use serde_json::{Map, Value as Json, json};

use crate::digest::{digest, identities_of};
use crate::distribution_api::PyJointDistributionArtifact;
use crate::measurement_model_api::{
    list, member, model_json, object, opt_text, parse, parse_model, present, real,
    reject_unknown_keys, small, text, texts,
};

// ---------------------------------------------------------------------------
// Refusals as data.
// ---------------------------------------------------------------------------

/// The `kind` of the Python `ExportedArtifact` that a bridge claim's `export` creates (a bridged
/// mean and a bridge of draws alike).
const BRIDGE_KIND: &str = "scientific_bridge_v1";
/// The `kind` of the Python `ExportedArtifact` that a measurement model's export creates
/// (`antecedent.measurement_models`).
const MEASUREMENT_KIND: &str = "measurement_model_v1";

/// The refusal of a container the binding could not open as a bridge artifact.
fn container_refusal_json(error: &antecedent::io::IoError) -> String {
    refusal_json(&ScientificBridgeRefusal {
        code: error.reason_code().unwrap_or(antecedent::reason::reason_code!("invalid_argument")),
        detail: error
            .reason_detail()
            .map_or_else(|| "scientific_bridge.artifact_invalid".to_owned(), str::to_owned),
        message: error.to_string(),
        remedy: Some("supply an intact scientific_bridge_v1 artifact".to_owned()),
    })
}

/// The exported bridge as a study container holding the artifact, with the artifact identity.
fn sealed_export(py: Python<'_>, done: antecedent::analysis::ScientificBridgeExport) -> Exported {
    match crate::bridge::family_output_io(BRIDGE_KIND, &json!(done.identity), &done.bytes) {
        Ok(container) => (Some((PyBytes::new(py, &container).unbind(), done.identity)), None),
        Err(error) => (None, Some(container_refusal_json(&error))),
    }
}

fn refusal_json(refusal: &ScientificBridgeRefusal) -> String {
    crate::bridge::compact_refusal_json(
        refusal.code,
        "scientific_bridge",
        &refusal.detail,
        &refusal.message,
        refusal.remedy.as_deref(),
    )
}

fn external_refusal_json(refusal: &antecedent::contract::ExternalRefusal) -> String {
    crate::bridge::compact_refusal_value(
        refusal.code,
        "scientific_bridge",
        &refusal.detail,
        refusal.remedy.unwrap_or_default(),
        refusal.offending.as_deref(),
        refusal.remedy,
    )
    .to_string()
}

/// The snapshot the receiver last verified, when it supplied one; offline otherwise, so that
/// applicability is unknown (`null`) rather than assumed.
fn current_snapshot_of(text: Option<&str>) -> PyResult<Option<SemanticDigest>> {
    text.map(|text| digest(text, "current_snapshot")).transpose()
}

fn freshness_of(
    source: &ClaimEnvelope,
    bridged: &BridgedClaim,
    current: Option<SemanticDigest>,
    withdrawn: bool,
    superseded: bool,
) -> String {
    let standing =
        source.freshness(current, current, superseded.then_some(source.claim_id), withdrawn, true);
    let derived = bridged.freshness(&standing);
    json!({
        "historically_valid": derived.historically_valid,
        "currently_applicable": derived.currently_applicable,
    })
    .to_string()
}

// ---------------------------------------------------------------------------
// Declarations.
// ---------------------------------------------------------------------------

fn parse_quantity(value: &Json) -> PyResult<ScientificQuantity> {
    let wire: ScientificQuantityWire = serde_json::from_value(value.clone())
        .map_err(|error| crate::value_err(format!("invalid quantity declaration: {error}")))?;
    ScientificQuantity::try_from(wire).map_err(crate::value_err)
}

fn quantity_json(quantity: &ScientificQuantity) -> Json {
    serde_json::to_value(ScientificQuantityWire::from(quantity)).unwrap_or(Json::Null)
}

fn parse_scope(value: &Json, what: &str) -> PyResult<BridgeScope> {
    let map = object(value, what)?;
    Ok(BridgeScope {
        population_id: text(map, "population_id")?,
        regime_id: text(map, "regime_id")?,
    })
}

fn scope_json(scope: &BridgeScope) -> Json {
    json!({"population_id": scope.population_id, "regime_id": scope.regime_id})
}

fn parse_endpoint(value: &Json, what: &str) -> PyResult<BridgeEndpoint> {
    let map = object(value, what)?;
    let name = text(map, "class")?;
    let class = QuantityClass::from_name(&name)
        .ok_or_else(|| crate::value_err(format!("unknown quantity class `{name}`")))?;
    Ok(BridgeEndpoint { quantity: parse_quantity(member(map, "quantity")?)?, class })
}

fn endpoint_json(endpoint: &BridgeEndpoint) -> Json {
    json!({"quantity": quantity_json(&endpoint.quantity), "class": endpoint.class.as_str()})
}

fn parse_value_kind(map: &Map<String, Json>, key: &str) -> PyResult<ValueKind> {
    let name = text(map, key)?;
    ValueKind::from_name(&name)
        .ok_or_else(|| crate::value_err(format!("unknown value kind `{name}`")))
}

fn parse_mapping(value: &Json) -> PyResult<BridgeMapping> {
    let map = object(value, "bridge mapping")?;
    Ok(match text(map, "kind")?.as_str() {
        "identity" => BridgeMapping::Identity,
        "affine" => {
            BridgeMapping::Affine { intercept: real(map, "intercept")?, slope: real(map, "slope")? }
        }
        "trial_level_linear" => {
            let mut trials = Vec::new();
            for entry in list(map, "trials")? {
                let pair = entry.as_array().filter(|pair| pair.len() == 2).ok_or_else(|| {
                    crate::value_err("a validation trial is a [surrogate, terminal] pair")
                })?;
                let number = |index: usize| {
                    pair[index]
                        .as_f64()
                        .ok_or_else(|| crate::value_err("a trial effect must be a number"))
                };
                trials.push(TrialEffectPair {
                    surrogate_effect: number(0)?,
                    terminal_effect: number(1)?,
                });
            }
            BridgeMapping::TrialLevelLinear(TrialLevelValidation {
                trials,
                min_trials: small(map, "min_trials")?,
                min_r_squared: real(map, "min_r_squared")?,
            })
        }
        "measurement_correction" => {
            BridgeMapping::MeasurementCorrection(Box::new(parse_model(member(map, "model")?)?))
        }
        other => return Err(crate::value_err(format!("unknown bridge mapping `{other}`"))),
    })
}

fn mapping_json(mapping: &BridgeMapping) -> Json {
    match mapping {
        BridgeMapping::Identity => json!({"kind": "identity"}),
        BridgeMapping::Affine { intercept, slope } => {
            json!({"kind": "affine", "intercept": intercept, "slope": slope})
        }
        BridgeMapping::TrialLevelLinear(validation) => json!({
            "kind": "trial_level_linear",
            "trials": validation
                .trials
                .iter()
                .map(|t| json!([t.surrogate_effect, t.terminal_effect]))
                .collect::<Vec<_>>(),
            "min_trials": validation.min_trials,
            "min_r_squared": validation.min_r_squared,
        }),
        BridgeMapping::MeasurementCorrection(model) => json!({
            "kind": "measurement_correction",
            "model": model_json(model),
            "model_identity": model.identities().model.to_hex(),
        }),
        _ => json!({"kind": "unrecognized"}),
    }
}

fn parse_assumption(value: &Json) -> PyResult<BridgeAssumption> {
    let map = object(value, "bridge assumption")?;
    let name = text(map, "kind")?;
    let kind = AssumptionKind::from_name(&name)
        .ok_or_else(|| crate::value_err(format!("unknown assumption kind `{name}`")))?;
    Ok(BridgeAssumption {
        id: text(map, "id")?,
        kind,
        statement: text(map, "statement")?,
        evidence: opt_text(map, "evidence")?,
    })
}

pub(crate) fn parse_contract(value: &Json) -> PyResult<BridgeContract> {
    let map = object(value, "bridge contract")?;
    reject_unknown_keys(
        map,
        &[
            "kind",
            "source",
            "target",
            "source_value",
            "target_value",
            "evidence_scope",
            "mapping",
            "assumptions",
            "transport",
            "mapping_uncertainty",
            "source_dependence",
            "estimand_bridge",
        ],
        "a bridge contract",
    )?;
    let name = text(map, "kind")?;
    let kind = BridgeKind::from_name(&name)
        .ok_or_else(|| crate::value_err(format!("unknown bridge kind `{name}`")))?;
    let assumptions =
        list(map, "assumptions")?.iter().map(parse_assumption).collect::<PyResult<Vec<_>>>()?;
    let transport = match present(map, "transport") {
        None => None,
        Some(value) => {
            let premise = object(value, "transportability premise")?;
            reject_unknown_keys(
                premise,
                &["id", "statement", "established_in", "applies_to", "evidence"],
                "a transportability premise",
            )?;
            Some(TransportabilityPremise {
                id: text(premise, "id")?,
                statement: text(premise, "statement")?,
                established_in: parse_scope(member(premise, "established_in")?, "established_in")?,
                applies_to: parse_scope(member(premise, "applies_to")?, "applies_to")?,
                evidence: opt_text(premise, "evidence")?,
            })
        }
    };
    Ok(BridgeContract {
        kind,
        source: parse_endpoint(member(map, "source")?, "source endpoint")?,
        target: parse_endpoint(member(map, "target")?, "target endpoint")?,
        source_value: parse_value_kind(map, "source_value")?,
        target_value: parse_value_kind(map, "target_value")?,
        evidence_scope: parse_scope(member(map, "evidence_scope")?, "evidence_scope")?,
        mapping: parse_mapping(member(map, "mapping")?)?,
        assumptions,
        transport,
        mapping_uncertainty: present(map, "mapping_uncertainty")
            .map(parse_mapping_uncertainty)
            .transpose()?,
        source_dependence: present(map, "source_dependence")
            .map(parse_source_dependence)
            .transpose()?,
        estimand_bridge: present(map, "estimand_bridge").map(parse_estimand_bridge).transpose()?,
    })
}

fn parse_mapping_uncertainty(value: &Json) -> PyResult<MappingUncertainty> {
    let map = object(value, "mapping uncertainty")?;
    reject_unknown_keys(
        map,
        &["id", "intercept_variance", "slope_variance", "intercept_slope_covariance"],
        "a mapping uncertainty",
    )?;
    Ok(MappingUncertainty {
        id: text(map, "id")?,
        intercept_variance: real(map, "intercept_variance")?,
        slope_variance: real(map, "slope_variance")?,
        intercept_slope_covariance: real(map, "intercept_slope_covariance")?,
    })
}

fn parse_source_dependence(value: &Json) -> PyResult<SourceMappingDependence> {
    let map = object(value, "source dependence")?;
    reject_unknown_keys(map, &["kind", "evidence", "covariance"], "a source dependence")?;
    Ok(match text(map, "kind")?.as_str() {
        "shared_trial_mean" => {
            SourceMappingDependence::SharedTrialMean { evidence: text(map, "evidence")? }
        }
        "independent" => SourceMappingDependence::Independent { evidence: text(map, "evidence")? },
        "slope_covariance" => SourceMappingDependence::SlopeCovariance {
            covariance: real(map, "covariance")?,
            evidence: text(map, "evidence")?,
        },
        other => {
            return Err(crate::value_err(format!("unknown source dependence `{other}`")));
        }
    })
}

fn parse_exposure(value: &Json, what: &str) -> PyResult<ExposureSetting> {
    let map = object(value, what)?;
    reject_unknown_keys(
        map,
        &[
            "population_id",
            "time_start",
            "time_end",
            "dose",
            "dose_units",
            "duration",
            "duration_units",
            "exposure_regime",
        ],
        what,
    )?;
    Ok(ExposureSetting {
        population_id: text(map, "population_id")?,
        time_start: text(map, "time_start")?,
        time_end: text(map, "time_end")?,
        dose: real(map, "dose")?,
        dose_units: text(map, "dose_units")?,
        duration: real(map, "duration")?,
        duration_units: text(map, "duration_units")?,
        exposure_regime: text(map, "exposure_regime")?,
    })
}

fn parse_estimand_bridge(value: &Json) -> PyResult<EstimandBridge> {
    let map = object(value, "estimand bridge")?;
    reject_unknown_keys(
        map,
        &[
            "id",
            "experiment_id",
            "experiment",
            "target",
            "recency_delta",
            "recency_units",
            "spend_delta",
            "spend_units",
        ],
        "an estimand bridge",
    )?;
    Ok(EstimandBridge {
        id: text(map, "id")?,
        experiment_id: text(map, "experiment_id")?,
        experiment: parse_exposure(member(map, "experiment")?, "experiment setting")?,
        target: parse_exposure(member(map, "target")?, "target setting")?,
        recency_delta: real(map, "recency_delta")?,
        recency_units: text(map, "recency_units")?,
        spend_delta: real(map, "spend_delta")?,
        spend_units: text(map, "spend_units")?,
    })
}

fn exposure_json(setting: &ExposureSetting) -> Json {
    json!({
        "population_id": setting.population_id,
        "time_start": setting.time_start,
        "time_end": setting.time_end,
        "dose": setting.dose,
        "dose_units": setting.dose_units,
        "duration": setting.duration,
        "duration_units": setting.duration_units,
        "exposure_regime": setting.exposure_regime,
    })
}

fn contract_json(contract: &BridgeContract) -> Json {
    let mut declared = json!({
        "kind": contract.kind.as_str(),
        "source": endpoint_json(&contract.source),
        "target": endpoint_json(&contract.target),
        "source_value": contract.source_value.as_str(),
        "target_value": contract.target_value.as_str(),
        "evidence_scope": scope_json(&contract.evidence_scope),
        "mapping": mapping_json(&contract.mapping),
        "assumptions": contract.assumptions.iter().map(|a| json!({
            "id": a.id,
            "kind": a.kind.as_str(),
            "statement": a.statement,
            "evidence": a.evidence,
        })).collect::<Vec<_>>(),
        "transport": contract.transport.as_ref().map(|p| json!({
            "id": p.id,
            "statement": p.statement,
            "established_in": scope_json(&p.established_in),
            "applies_to": scope_json(&p.applies_to),
            "evidence": p.evidence,
        })),
    });
    // The extended declarations are listed only where the contract makes them, so a
    // contract that declares none reads exactly as before.
    if let Some(uncertainty) = &contract.mapping_uncertainty {
        declared["mapping_uncertainty"] = json!({
            "id": uncertainty.id,
            "intercept_variance": uncertainty.intercept_variance,
            "slope_variance": uncertainty.slope_variance,
            "intercept_slope_covariance": uncertainty.intercept_slope_covariance,
        });
    }
    match &contract.source_dependence {
        Some(SourceMappingDependence::SharedTrialMean { evidence }) => {
            declared["source_dependence"] =
                json!({"kind": "shared_trial_mean", "evidence": evidence});
        }
        Some(SourceMappingDependence::Independent { evidence }) => {
            declared["source_dependence"] = json!({"kind": "independent", "evidence": evidence});
        }
        Some(SourceMappingDependence::SlopeCovariance { covariance, evidence }) => {
            declared["source_dependence"] = json!({
                "kind": "slope_covariance",
                "covariance": covariance,
                "evidence": evidence,
            });
        }
        _ => {}
    }
    if let Some(bridge) = &contract.estimand_bridge {
        declared["estimand_bridge"] = json!({
            "id": bridge.id,
            "experiment_id": bridge.experiment_id,
            "experiment": exposure_json(&bridge.experiment),
            "target": exposure_json(&bridge.target),
            "recency_delta": bridge.recency_delta,
            "recency_units": bridge.recency_units,
            "spend_delta": bridge.spend_delta,
            "spend_units": bridge.spend_units,
        });
    }
    declared
}

/// A declared source claim. The envelope carries only what a derivation
/// depends on; the reasoning slots are unavailable.
pub(crate) fn parse_claim(value: &Json) -> PyResult<ClaimEnvelope> {
    let map = object(value, "source claim")?;
    reject_unknown_keys(
        map,
        &["claim_id", "kind", "value", "units", "identities", "evaluated", "evidence", "execution"],
        "a source claim",
    )?;
    let kind_name = text(map, "kind")?;
    let kind = ClaimKind::from_name(&kind_name)
        .ok_or_else(|| crate::value_err(format!("unknown claim kind `{kind_name}`")))?;
    let identities = identities_of(member(map, "identities")?)?;
    let status = text(map, "evaluated")?;
    let evaluated = DomainStatus::from_name(&status)
        .ok_or_else(|| crate::value_err(format!("unknown domain status `{status}`")))?;
    let execution = match opt_text(map, "execution")? {
        Some(text) => Some(digest(&text, "the execution identity")?),
        None => None,
    };
    let value = match present(map, "value") {
        None => None,
        Some(number) => Some(
            number.as_f64().ok_or_else(|| crate::value_err("claim `value` must be a number"))?,
        ),
    };
    let evidence: Vec<Arc<str>> =
        texts(map, "evidence")?.iter().map(|item| Arc::from(item.as_str())).collect();
    Ok(ClaimEnvelope::new(
        digest(&text(map, "claim_id")?, "the claim identity")?,
        identities,
        kind,
        value,
        opt_text(map, "units")?.as_deref().map(Arc::from),
        ReasoningView::new(
            SlotAvailability::unavailable("declared_source"),
            SlotAvailability::unavailable("declared_source"),
            SlotAvailability::unavailable("declared_source"),
            SlotAvailability::unavailable("declared_source"),
        ),
        ClaimDomains::new(DomainStatus::Unknown, DomainStatus::Unknown, evaluated),
        execution,
        evidence,
    ))
}

// ---------------------------------------------------------------------------
// Results as JSON.
// ---------------------------------------------------------------------------

fn propagation_json(propagation: &PointPropagation) -> Json {
    json!({
        "construction": propagation.construction,
        "source_value": propagation.source_value,
        "source_standard_error": propagation.source_standard_error,
        "plug_in_value": propagation.plug_in_value,
        "mean": propagation.mean,
        "variance": propagation.variance,
        "propagated_mean": propagation.propagated_mean(),
        "reading": propagation.reading(),
        "calibration": propagation.calibration(),
        "measurement": crate::measurement_api::measurement_value(
            &ScientificBridgeResult::propagation_measurement()
        ),
        "mapping_uncertainty": propagation.mapping_uncertainty.as_ref().map(|u| u.id.as_str()),
        "dependence": match &propagation.dependence {
            SourceMappingDependence::Independent { evidence } => json!({
                "kind": "independent", "evidence": evidence, "covariance": 0.0
            }),
            SourceMappingDependence::SlopeCovariance { covariance, evidence } => json!({
                "kind": "slope_covariance", "evidence": evidence, "covariance": covariance
            }),
            _ => Json::Null,
        },
        "nonlinear": propagation.nonlinear.map(|n| json!({
            "map": n.map.as_str(),
            "map_of_mean": n.map_of_mean,
            "expectation": n.expectation,
        })),
    })
}

fn components_json(claim: &ClaimEnvelope) -> Json {
    match &claim.reasoning.uncertainty {
        SlotAvailability::Available(slot) => Json::Array(
            slot.components
                .iter()
                .map(|c| {
                    json!({
                        "source": c.source.as_str(),
                        "target": c.target.to_string(),
                        "omitted": c.omitted,
                    })
                })
                .collect(),
        ),
        _ => Json::Array(Vec::new()),
    }
}

fn parse_nonlinear(map: &Map<String, Json>) -> PyResult<Option<NonlinearMap>> {
    match present(map, "nonlinear") {
        None => Ok(None),
        Some(value) => match value.as_str() {
            Some("square") => Ok(Some(NonlinearMap::Square)),
            Some("exponential") => Ok(Some(NonlinearMap::Exponential)),
            _ => Err(crate::value_err("source `nonlinear` must be `square` or `exponential`")),
        },
    }
}

fn bridged_json(bridged: &BridgedClaim) -> Json {
    let claim = &bridged.claim;
    json!({
        "propagation": bridged.propagation.as_ref().map(propagation_json),
        "uncertainty_components": components_json(claim),
        "kind": bridged.kind().as_str(),
        "source_value": bridged.source_value,
        "value": bridged.value,
        "value_kind": bridged.value_kind.as_str(),
        "mapping": bridged.mapping.as_str(),
        "fit": bridged.fit.map(|fit| json!({
            "intercept": fit.intercept,
            "slope": fit.slope,
            "r_squared": fit.r_squared,
            "trials": fit.trials,
            "surrogate_min": fit.surrogate_min,
            "surrogate_max": fit.surrogate_max,
        })),
        "source_claim_id": bridged.source_claim_id.to_hex(),
        "claim_id": claim.claim_id.to_hex(),
        "contract_identity": bridged.contract_identity.to_hex(),
        "transported": bridged.transported,
        "units": claim.outcome_units.as_deref(),
        "domains": {
            "identification": claim.domains.identification.as_str(),
            "support": claim.domains.support.as_str(),
            "evaluated": claim.domains.evaluated.as_str(),
        },
        "identification_available": claim.reasoning.identification.is_available(),
        "support_available": claim.reasoning.support.is_available(),
        "uncertainty_available": claim.reasoning.uncertainty.is_available(),
        "evidence": claim.evidence.iter().map(ToString::to_string).collect::<Vec<_>>(),
        "unresolved": bridged.receipt.unresolved.iter().map(ToString::to_string).collect::<Vec<_>>(),
        "unavailable": bridged
            .receipt
            .unavailable_operations
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>(),
        "provenance": bridged.provenance.nodes.iter().map(|node| json!({
            "artifact_id": node.artifact_id.to_string(),
            "operation": node.operation.to_string(),
            "parents": node.parents.iter().map(ToString::to_string).collect::<Vec<_>>(),
        })).collect::<Vec<_>>(),
        "contract": contract_json(&bridged.contract),
    })
}

fn source_json(claim: &ClaimEnvelope) -> Json {
    json!({
        "claim_id": claim.claim_id.to_hex(),
        "kind": claim.kind.as_str(),
        "value": claim.value,
        "units": claim.outcome_units.as_deref(),
        "evaluated": claim.domains.evaluated.as_str(),
        "identification_domain": claim.domains.identification.as_str(),
        "support_domain": claim.domains.support.as_str(),
        "program_identity": claim.identities.program.map(|p| p.to_hex()),
        "data_snapshot": claim.identities.data_snapshot.to_hex(),
        "evidence": claim.evidence.iter().map(ToString::to_string).collect::<Vec<_>>(),
    })
}

// ---------------------------------------------------------------------------
// Handles.
// ---------------------------------------------------------------------------

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct MeasurementBridgeWire {
    version: u8,
    contract: String,
    measurement: Vec<u8>,
    retained: String,
    model_identity: String,
    models: String,
    structure: Option<String>,
    binding: String,
    transport_identity: String,
    claim_identity: String,
}

fn replay_measurement_wire(wire: &MeasurementBridgeWire) -> PyResult<ScientificBridgeResult> {
    if wire.version != 1 {
        return Err(crate::value_err("measurement bridge receipt version invalid"));
    }
    let contract = parse_contract(&parse(&wire.contract, "bridge contract")?)?;
    let bridge =
        PreparedScientificBridge::prepare(contract).map_err(|e| crate::value_err(e.to_string()))?;
    // The retained identity is of the exported container: bind it there, then replay the family
    // artifact the container holds under that family's own identity.
    let retained = antecedent::io::RetainedArtifactIdentity::from_hex(&wire.retained)
        .map_err(|e| crate::value_err(e.to_string()))?;
    antecedent::io::bind_retained_artifact(&wire.measurement, &retained)
        .map_err(|e| crate::value_err(e.to_string()))?;
    let measurement = crate::bridge::family_input(&wire.measurement, MEASUREMENT_KIND)?;
    let retained = antecedent::io::RetainedArtifactIdentity::of_bytes(&measurement);
    let models = crate::measurement_model_api::parse_models(&wire.models)?;
    let structure =
        crate::measurement_model_api::parse_optional_structure(wire.structure.as_deref())?;
    let binding = crate::measurement_model_api::parse_analysis_binding(
        &crate::measurement_model_api::parse(&wire.binding, "analysis binding")?,
    )?;
    let result =
        antecedent::analysis::scientific_bridge_measurement::derive_measurement_bridge_expecting_in(
            &bridge,
            &measurement,
            &retained,
            &wire.model_identity,
            &models,
            structure.as_ref(),
            &binding,
            &wire.transport_identity,
            &crate::execution_api::context(0),
        )
        .map_err(crate::value_err)?;
    if !wire.claim_identity.is_empty()
        && result.bridged().claim.claim_id.to_hex() != wire.claim_identity
    {
        return Err(crate::value_err("measurement bridge claim replay differs"));
    }
    Ok(result)
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct JointMeasurementMap {
    reference_variable: usize,
    recorded_variable: usize,
    reference_levels: [u16; 2],
    recorded_levels: [u16; 2],
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct FiniteJointEnvelope {
    version: u8,
    decision: Vec<u8>,
    decision_retained: String,
    bridge: Option<Vec<u8>>,
    bridge_retained: Option<String>,
    measurement_map: Option<JointMeasurementMap>,
}

fn verified_joint_measurement(
    bytes: &[u8],
    retained_text: &str,
    map: &JointMeasurementMap,
) -> PyResult<(antecedent::analysis::finite_joint_observation::MeasurementBinding, String)> {
    let _admission = admit_bytes(bytes.len(), "measurement bridge receipt")?;
    let retained = antecedent::io::RetainedArtifactIdentity::from_hex(retained_text)
        .map_err(|e| crate::value_err(e.to_string()))?;
    antecedent::io::bind_retained_artifact(bytes, &retained)
        .map_err(|e| crate::value_err(e.to_string()))?;
    crate::transport_common::refuse_untrusted_artifact(
        bytes.len(),
        None,
        "measurement bridge receipt",
    )?;
    let wire: MeasurementBridgeWire = antecedent::io::convert::from_cbor(bytes)
        .map_err(|e| crate::serialization_err(e.to_string()))?;
    if wire.claim_identity.is_empty() {
        return Err(crate::value_err("measurement bridge receipt has no claim identity"));
    }
    let _ = replay_measurement_wire(&wire)?;
    let models = crate::measurement_model_api::parse_models(&wire.models)?;
    let structure =
        crate::measurement_model_api::parse_optional_structure(wire.structure.as_deref())?;
    let binding = crate::measurement_model_api::parse_analysis_binding(
        &crate::measurement_model_api::parse(&wire.binding, "analysis binding")?,
    )?;
    let transport = antecedent::analysis::transported_measurement::transport_measurement_in(
        &models,
        structure.as_ref(),
        &binding,
        &crate::execution_api::context(0),
    )
    .map_err(|e| crate::value_err(e.to_string()))?;
    if transport.receipt().identity.to_hex() != wire.transport_identity {
        return Err(crate::value_err("measurement transport identity changed"));
    }
    // The joint source reads the measurement family the receipt's container holds, retained
    // under that family's own identity.
    let measurement = crate::bridge::family_input(&wire.measurement, MEASUREMENT_KIND)?;
    let measurement_retained = antecedent::io::RetainedArtifactIdentity::of_bytes(&measurement);
    let binding = antecedent::analysis::finite_joint_observation::MeasurementBinding {
        artifact: measurement,
        retained_identity: measurement_retained.to_hex(),
        model_identity: wire.model_identity,
        reference_variable: map.reference_variable,
        recorded_variable: map.recorded_variable,
        reference_levels: map.reference_levels,
        recorded_levels: map.recorded_levels,
        validation_population: transport.receipt().source_population.clone(),
    };
    Ok((binding, wire.transport_identity))
}

fn joint_evidence_membership(
    request: &antecedent::analysis::finite_joint_observation::Request,
    transport_identity: Option<&str>,
) -> PyResult<String> {
    use antecedent::analysis::evidence_ledger::ObservationId;
    use std::collections::{BTreeMap, BTreeSet};

    let observation =
        |namespace: &str, key: &str| ObservationId::from_key(namespace, key.as_bytes()).to_hex();
    let mut membership = BTreeMap::<&str, Vec<String>>::new();
    let mut measured_fields = BTreeMap::<String, BTreeSet<usize>>::new();
    if let Some(binding) = &request.measurement {
        let measurement =
            antecedent::analysis::measurement_model::consume_measurement_model_artifact(
                &binding.artifact,
                &binding.model_identity,
            )
            .map_err(|error| crate::value_err(error.to_string()))?;
        let rows = measurement
            .binary_observation_rows()
            .ok_or_else(|| crate::value_err("replayed measurement has no survey membership"))?;
        let validation = rows.validation.as_ref().ok_or_else(|| {
            crate::value_err("replayed measurement has no calibration membership")
        })?;
        let survey =
            rows.rows.iter().map(|(key, _)| observation(&rows.namespace, key)).collect::<Vec<_>>();
        let calibration = validation
            .rows
            .iter()
            .map(|(key, _, _)| observation(&validation.namespace, key))
            .collect::<Vec<_>>();
        for id in &survey {
            measured_fields.entry(id.clone()).or_default().insert(binding.recorded_variable);
        }
        for id in &calibration {
            measured_fields
                .entry(id.clone())
                .or_default()
                .extend([binding.reference_variable, binding.recorded_variable]);
        }
        membership.insert("survey", survey);
        membership.insert("calibration", calibration);
    }
    let observations = request
        .rows
        .iter()
        .filter_map(|row| {
            let id = observation(&row.namespace, &row.key);
            let measured = measured_fields.get(&id);
            row.values
                .iter()
                .enumerate()
                .any(|(field, value)| {
                    value.is_some() && measured.is_none_or(|fields| !fields.contains(&field))
                })
                .then_some(id)
        })
        .collect::<Vec<_>>();
    if !observations.is_empty() {
        membership.insert("observations", observations);
    }
    Ok(json!({"membership": membership, "transport_identity": transport_identity}).to_string())
}

/// Observation membership of every source of a joint participant declaration, keyed by source id.
fn joint_participant_membership(
    request: &antecedent::analysis::joint_participant_inference::Request,
) -> String {
    use antecedent::analysis::evidence_ledger::ObservationId;
    use std::collections::BTreeMap;

    let membership = request
        .sources
        .iter()
        .map(|source| {
            let ids = source
                .rows
                .iter()
                .map(|row| ObservationId::from_key(&source.namespace, row.key.as_bytes()).to_hex())
                .collect::<Vec<_>>();
            (source.id.as_str(), ids)
        })
        .collect::<BTreeMap<_, _>>();
    json!({"membership": membership, "transport_identity": Json::Null}).to_string()
}

/// Admit the working bytes of a retained artifact against the execution's memory limit and
/// admission pool; a refusal is a resource error, never a fixed size cap.
fn admit_bytes(len: usize, what: &str) -> PyResult<impl Sized> {
    let ctx = crate::execution_api::context(0);
    let quote = (len as u64).saturating_mul(4).saturating_add(64 * 1024);
    if ctx.memory_limit_bytes().is_some_and(|limit| quote > limit) {
        return Err(crate::CausalResourceError::new_err(format!("{what} exceeds memory limit")));
    }
    ctx.acquire_admission(0, quote)
        .map_err(|error| crate::CausalResourceError::new_err(format!("{what} admission: {error}")))
}

/// A refused admission is always a resource refusal, or a cancellation when the context was
/// cancelled while waiting; no message text decides which.
fn finite_joint_admission_error(
    error: impl ToString,
    ctx: &antecedent::prelude::ExecutionContext,
) -> PyErr {
    let error = error.to_string();
    if ctx.cancellation.is_cancelled() {
        crate::CausalCancelledError::new_err(error)
    } else {
        crate::CausalResourceError::new_err(error)
    }
}

fn finite_joint_refusal(
    code: &str,
    detail: &str,
    message: &str,
    ctx: &antecedent::prelude::ExecutionContext,
) -> PyErr {
    let text = format!("{detail}: {message}");
    if code == antecedent::reason::reason_code!("cancelled_no_claim")
        || ctx.cancellation.is_cancelled()
    {
        crate::CausalCancelledError::new_err(text)
    } else if code == antecedent::reason::reason_code!("route_not_supported") {
        if detail.ends_with(".bounds_exceeded") {
            crate::CausalResourceError::new_err(text)
        } else {
            crate::refusal(code, text)
        }
    } else {
        crate::value_err_code(code, text)
    }
}

fn finite_joint_output(
    result: &antecedent::design::decision_eval::DecisionResult,
    contract_json: String,
    law: PyJointDistributionArtifact,
) -> PyResult<(String, String, PyJointDistributionArtifact)> {
    let result_json = antecedent::design::decision_artifact::result_to_json(result, &law.artifact)
        .map_err(|e| crate::serialization_err(e.to_string()))?;
    let result_json = crate::decision_api::with_outcome(&result_json, result)?;
    Ok((result_json, contract_json, law))
}

#[pyfunction]
#[pyo3(signature = (request_json, contract_json, seed, bridge_receipt=None, bridge_retained=None, mapping_json=None))]
fn finite_joint_decision_produce(
    py: Python<'_>,
    request_json: &str,
    contract_json: &str,
    seed: u64,
    bridge_receipt: Option<&[u8]>,
    bridge_retained: Option<&str>,
    mapping_json: Option<&str>,
) -> PyResult<(String, String, PyJointDistributionArtifact, Vec<u8>)> {
    let ctx = crate::execution_api::context(seed);
    if ctx.cancellation.is_cancelled() {
        return Err(crate::CausalCancelledError::new_err("finite joint decision cancelled"));
    }
    let input_bytes = request_json
        .len()
        .saturating_add(contract_json.len())
        .saturating_add(bridge_receipt.map_or(0, <[u8]>::len))
        .saturating_add(mapping_json.map_or(0, str::len));
    let quote = (input_bytes as u64).saturating_mul(3).saturating_add(64 * 1024);
    if ctx.memory_limit_bytes().is_some_and(|limit| quote > limit) {
        return Err(crate::CausalResourceError::new_err(
            "finite joint declaration exceeds memory limit",
        ));
    }
    let preflight = ctx.acquire_admission(0, quote).map_err(|error| {
        finite_joint_admission_error(format!("finite joint input admission: {error}"), &ctx)
    })?;
    let mut request: antecedent::analysis::finite_joint_observation::Request =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(request_json)?)
            .map_err(|e| crate::value_err(format!("invalid finite joint declaration: {e}")))?;
    if request.measurement.is_some() {
        return Err(crate::value_err(
            "measurement binding must come from a checked bridge receipt",
        ));
    }
    let (bridge, bridge_id, map) = match (bridge_receipt, bridge_retained, mapping_json) {
        (None, None, None) => (None, None, None),
        (Some(bytes), Some(id), Some(mapping)) => {
            let map: JointMeasurementMap =
                crate::bridge::from_str_bounded(crate::bridge::admit_text(mapping)?)
                    .map_err(|e| crate::value_err(e.to_string()))?;
            request.measurement = Some(verified_joint_measurement(bytes, id, &map)?.0);
            (Some(bytes.to_vec()), Some(id.to_owned()), Some(map))
        }
        _ => {
            return Err(crate::value_err(
                "measurement bridge bytes, retained identity and mapping must be supplied together",
            ));
        }
    };
    let contract = antecedent::design::decision_artifact::contract_from_json_within(
        contract_json,
        &crate::transport_common::execution_context(0, None, None),
    )
    .map_err(|e| crate::serialization_err(e.to_string()))?;
    crate::detach_catch(py, move || {
        let _preflight = preflight;
        let (receipt, result, law) =
            antecedent::analysis::finite_joint_observation::DecisionReceipt::produce(
                request,
                contract.clone(),
                &ctx,
            )
            .map_err(|error| {
                finite_joint_refusal(error.code, error.detail, &error.message, &ctx)
            })?;
        let decision = receipt.to_bytes().map_err(|error| {
            finite_joint_refusal(error.code, error.detail, &error.message, &ctx)
        })?;
        let decision_retained =
            antecedent::io::RetainedArtifactIdentity::of_bytes(&decision).to_hex();
        let envelope = FiniteJointEnvelope {
            version: 1,
            decision,
            decision_retained,
            bridge,
            bridge_retained: bridge_id,
            measurement_map: map,
        };
        let quote = (envelope.decision.len() as u64)
            .saturating_add(envelope.bridge.as_ref().map_or(0, |bytes| bytes.len() as u64))
            .saturating_mul(3)
            .saturating_add(64 * 1024);
        if ctx.memory_limit_bytes().is_some_and(|limit| quote > limit) {
            return Err(crate::CausalResourceError::new_err(
                "finite joint receipt exceeds memory limit",
            ));
        }
        let _admission = ctx.acquire_admission(0, quote).map_err(|error| {
            finite_joint_admission_error(format!("finite joint receipt admission: {error}"), &ctx)
        })?;
        let bytes = antecedent::io::to_cbor(&envelope)
            .map_err(|e| crate::serialization_err(e.to_string()))?;
        let contract_json = antecedent::design::decision_artifact::contract_to_json(&contract)
            .map_err(|e| crate::serialization_err(e.to_string()))?;
        let source = PyJointDistributionArtifact { artifact: law, source_claim: None };
        let (result, contract, law) = finite_joint_output(&result, contract_json, source)?;
        Ok((result, contract, law, bytes))
    })
}

#[pyfunction]
#[pyo3(signature = (bytes, retained_text, seed, *, with_evidence=false))]
fn finite_joint_decision_consume(
    py: Python<'_>,
    bytes: &[u8],
    retained_text: &str,
    seed: u64,
    with_evidence: bool,
) -> PyResult<(String, String, PyJointDistributionArtifact, Option<String>)> {
    let ctx = crate::execution_api::context(seed);
    if ctx.cancellation.is_cancelled() {
        return Err(crate::CausalCancelledError::new_err("finite joint replay cancelled"));
    }
    let quote = (bytes.len() as u64).saturating_mul(3).saturating_add(64 * 1024);
    if ctx.memory_limit_bytes().is_some_and(|limit| quote > limit) {
        return Err(crate::CausalResourceError::new_err(
            "finite joint receipt exceeds memory limit",
        ));
    }
    let admission = ctx.acquire_admission(0, quote).map_err(|error| {
        finite_joint_admission_error(format!("finite joint receipt admission: {error}"), &ctx)
    })?;
    let retained = antecedent::io::RetainedArtifactIdentity::from_hex(retained_text)
        .map_err(|e| crate::value_err(e.to_string()))?;
    antecedent::io::bind_retained_artifact(bytes, &retained)
        .map_err(|e| crate::value_err(e.to_string()))?;
    if bytes.len() > antecedent::io::artifact_admission::artifact_byte_ceiling(&ctx) {
        return Err(crate::CausalResourceError::new_err(
            "finite joint receipt exceeds the untrusted artifact ceiling",
        ));
    }
    let envelope: FiniteJointEnvelope = antecedent::io::convert::from_cbor(bytes)
        .map_err(|e| crate::serialization_err(e.to_string()))?;
    if envelope.version != 1 {
        return Err(crate::value_err("finite joint receipt version differs"));
    }
    let (expected, transport) =
        match (&envelope.bridge, &envelope.bridge_retained, &envelope.measurement_map) {
            (None, None, None) => (None, None),
            (Some(bridge), Some(id), Some(map)) => {
                let (binding, identity) = verified_joint_measurement(bridge, id, map)?;
                (Some(binding), Some(identity))
            }
            _ => return Err(crate::value_err("incomplete retained measurement bridge")),
        };
    let inner = antecedent::io::RetainedArtifactIdentity::from_hex(&envelope.decision_retained)
        .map_err(|e| crate::value_err(e.to_string()))?;
    crate::detach_catch(py, move || {
        let _admission = admission;
        let (receipt, result, law) =
            antecedent::analysis::finite_joint_observation::DecisionReceipt::consume_expecting(
                &envelope.decision,
                &inner,
                expected.as_ref(),
                &ctx,
            )
            .map_err(|error| {
                finite_joint_refusal(error.code, error.detail, &error.message, &ctx)
            })?;
        let contract = receipt.contract().map_err(crate::value_err)?;
        let contract_json = antecedent::design::decision_artifact::contract_to_json(&contract)
            .map_err(|e| crate::serialization_err(e.to_string()))?;
        let source = PyJointDistributionArtifact { artifact: law, source_claim: None };
        let evidence = with_evidence
            .then(|| joint_evidence_membership(receipt.request(), transport.as_deref()))
            .transpose()?;
        let (report, contract, law) = finite_joint_output(&result, contract_json, source)?;
        Ok((report, contract, law, evidence))
    })
}

#[pyfunction]
#[pyo3(signature = (request_json, contract_json, seed))]
fn joint_participant_decision_produce(
    py: Python<'_>,
    request_json: &str,
    contract_json: &str,
    seed: u64,
) -> PyResult<(String, String, PyJointDistributionArtifact, Vec<u8>, String)> {
    let ctx = crate::execution_api::context(seed);
    if ctx.cancellation.is_cancelled() {
        return Err(crate::CausalCancelledError::new_err("joint participant decision cancelled"));
    }
    let quote = ((request_json.len() + contract_json.len()) as u64)
        .saturating_mul(3)
        .saturating_add(64 * 1024);
    if ctx.memory_limit_bytes().is_some_and(|limit| quote > limit) {
        return Err(crate::CausalResourceError::new_err(
            "joint participant declaration exceeds memory limit",
        ));
    }
    let preflight = ctx.acquire_admission(0, quote).map_err(|error| {
        finite_joint_admission_error(format!("joint participant input admission: {error}"), &ctx)
    })?;
    let request: antecedent::analysis::joint_participant_inference::Request =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(request_json)?)
            .map_err(|e| crate::value_err(format!("invalid joint participant declaration: {e}")))?;
    let contract = antecedent::design::decision_artifact::contract_from_json_within(
        contract_json,
        &crate::transport_common::execution_context(0, None, None),
    )
    .map_err(|e| crate::serialization_err(e.to_string()))?;
    crate::detach_catch(py, move || {
        let _preflight = preflight;
        let (receipt, result, law, composition) =
            antecedent::analysis::joint_participant_inference::DecisionReceipt::produce(
                request,
                contract.clone(),
                &ctx,
            )
            .map_err(|error| {
                finite_joint_refusal(error.code, error.detail, &error.message, &ctx)
            })?;
        let bytes = receipt.to_bytes().map_err(|error| {
            finite_joint_refusal(error.code, error.detail, &error.message, &ctx)
        })?;
        let contract_json = antecedent::design::decision_artifact::contract_to_json(&contract)
            .map_err(|e| crate::serialization_err(e.to_string()))?;
        let composition = serde_json::to_string(&composition)
            .map_err(|e| crate::serialization_err(e.to_string()))?;
        let source = PyJointDistributionArtifact { artifact: law, source_claim: None };
        let (result, contract, law) = finite_joint_output(&result, contract_json, source)?;
        Ok((result, contract, law, bytes, composition))
    })
}

#[pyfunction]
#[pyo3(signature = (bytes, retained_text, seed, *, with_evidence=false))]
fn joint_participant_decision_consume(
    py: Python<'_>,
    bytes: &[u8],
    retained_text: &str,
    seed: u64,
    with_evidence: bool,
) -> PyResult<(String, String, PyJointDistributionArtifact, String, Option<String>)> {
    let ctx = crate::execution_api::context(seed);
    if ctx.cancellation.is_cancelled() {
        return Err(crate::CausalCancelledError::new_err("joint participant replay cancelled"));
    }
    let retained = antecedent::io::RetainedArtifactIdentity::from_hex(retained_text)
        .map_err(|e| crate::value_err(e.to_string()))?;
    crate::detach_catch(py, move || {
        let (receipt, result, law, composition) =
            antecedent::analysis::joint_participant_inference::DecisionReceipt::consume_expecting(
                bytes, &retained, &ctx,
            )
            .map_err(|error| {
                finite_joint_refusal(error.code, error.detail, &error.message, &ctx)
            })?;
        let contract = receipt.contract().map_err(crate::value_err)?;
        let contract_json = antecedent::design::decision_artifact::contract_to_json(&contract)
            .map_err(|e| crate::serialization_err(e.to_string()))?;
        let composition = serde_json::to_string(&composition)
            .map_err(|e| crate::serialization_err(e.to_string()))?;
        let evidence = with_evidence.then(|| joint_participant_membership(receipt.request()));
        let source = PyJointDistributionArtifact { artifact: law, source_claim: None };
        let (result, contract, law) = finite_joint_output(&result, contract_json, source)?;
        Ok((result, contract, law, composition, evidence))
    })
}

/// A checked bridge contract with its support verdict. Every method that
/// changes it returns a new handle and leaves this one untouched.
#[pyclass(name = "PreparedBridgeHandle", skip_from_py_object)]
pub(crate) struct PreparedBridgeHandle {
    inner: PreparedScientificBridge,
}

/// A derived claim and the source claim it was derived from.
#[pyclass(name = "BridgedClaimHandle", skip_from_py_object)]
pub(crate) struct BridgedClaimHandle {
    inner: ScientificBridgeResult,
}

/// A consumed artifact: the replayed derivation and the reduced source claim.
#[pyclass(name = "ConsumedBridgeHandle", skip_from_py_object)]
pub(crate) struct ConsumedBridgeHandle {
    inner: ConsumedScientificBridge,
}

type Derived = (Option<BridgedClaimHandle>, Option<String>);
type Prepared = (Option<PreparedBridgeHandle>, Option<String>);
type Exported = (Option<(Py<PyBytes>, String)>, Option<String>);

#[pymethods]
impl PreparedBridgeHandle {
    /// The checked contract as a declaration.
    fn contract_json(&self) -> String {
        contract_json(self.inner.contract()).to_string()
    }

    /// The identity of the contract.
    fn contract_identity(&self) -> String {
        self.inner.contract_identity().to_hex()
    }

    /// Whether the bridge carries evidence from another scope under a premise.
    fn transported(&self) -> bool {
        self.inner.transported()
    }

    /// Derive the claim for a declared source claim, or the refusal.
    #[pyo3(signature = (source_json, *, seed=0, cancel=None))]
    fn derive(
        &self,
        source_json: &str,
        seed: u64,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<Derived> {
        // Built on the calling thread: the Execution's policy is thread-local.
        let ctx = crate::transport_common::execution_context(seed, None, cancel);
        crate::catch_ffi(|| {
            let parsed = parse(source_json, "source claim")?;
            let map = object(&parsed, "source")?;
            let claim = parse_claim(member(map, "claim")?)?;
            let quantity = parse_quantity(member(map, "quantity")?)?;
            let source = BridgeSource { claim: &claim, quantity: &quantity };
            let standard_error =
                match present(map, "standard_error") {
                    None => None,
                    Some(number) => Some(number.as_f64().ok_or_else(|| {
                        crate::value_err("source `standard_error` must be a number")
                    })?),
                };
            let nonlinear = parse_nonlinear(map)?;
            Ok(match self.inner.derive_propagating_in(&source, standard_error, nonlinear, &ctx) {
                Ok(inner) => (Some(BridgedClaimHandle { inner }), None),
                Err(refusal) => (None, Some(refusal_json(&refusal))),
            })
        })
    }

    /// Recompute measurement and retain every premise needed for fresh replay.
    #[allow(clippy::too_many_arguments)]
    fn derive_measurement(
        &self,
        artifact: &[u8],
        retained_identity: &str,
        model_identity: &str,
        models_json: &str,
        structure_json: Option<&str>,
        binding_json: &str,
        transport_identity: &str,
    ) -> PyResult<(BridgedClaimHandle, Vec<u8>)> {
        let declarations_len = models_json
            .len()
            .saturating_add(binding_json.len())
            .saturating_add(structure_json.map_or(0, str::len));
        let _admission = admit_bytes(
            artifact.len().saturating_add(declarations_len),
            "measurement bridge input",
        )?;
        if retained_identity.len() != 64
            || model_identity.len() != 64
            || transport_identity.len() != 64
        {
            return Err(crate::value_err("measurement bridge identity is invalid"));
        }
        let mut wire = MeasurementBridgeWire {
            version: 1,
            contract: contract_json(self.inner.contract()).to_string(),
            measurement: artifact.to_vec(),
            retained: retained_identity.to_owned(),
            model_identity: model_identity.to_owned(),
            models: models_json.to_owned(),
            structure: structure_json.map(str::to_owned),
            binding: binding_json.to_owned(),
            transport_identity: transport_identity.to_owned(),
            claim_identity: String::new(),
        };
        let inner = replay_measurement_wire(&wire)?;
        wire.claim_identity = inner.bridged().claim.claim_id.to_hex();
        let receipt =
            antecedent::io::to_cbor(&wire).map_err(|e| crate::serialization_err(e.to_string()))?;
        Ok((BridgedClaimHandle { inner }, receipt))
    }

    /// Replay the same retained evidence and transport from an independently bound receipt.
    fn consume_measurement(
        &self,
        receipt: &[u8],
        retained_identity: &str,
    ) -> PyResult<BridgedClaimHandle> {
        let _admission = admit_bytes(receipt.len(), "measurement bridge receipt")?;
        let retained = antecedent::io::RetainedArtifactIdentity::from_hex(retained_identity)
            .map_err(|e| crate::value_err(e.to_string()))?;
        antecedent::io::bind_retained_artifact(receipt, &retained)
            .map_err(|e| crate::value_err(e.to_string()))?;
        crate::transport_common::refuse_untrusted_artifact(
            receipt.len(),
            None,
            "measurement bridge receipt",
        )?;
        let wire: MeasurementBridgeWire = antecedent::io::convert::from_cbor(receipt)
            .map_err(|e| crate::serialization_err(e.to_string()))?;
        if wire.claim_identity.is_empty() {
            return Err(crate::value_err("measurement bridge receipt has no claim identity"));
        }
        let inner = replay_measurement_wire(&wire)?;
        if inner.bridged().contract_identity != self.inner.contract_identity() {
            return Err(crate::value_err("measurement bridge contract differs"));
        }
        Ok(BridgedClaimHandle { inner })
    }

    /// A prepared bridge for a replacement contract, re-checked in full.
    fn with_contract(&self, contract_json: &str) -> PyResult<Prepared> {
        crate::catch_ffi(|| {
            let contract = parse_contract(&parse(contract_json, "bridge contract")?)?;
            Ok(match self.inner.with_contract(contract) {
                Ok(inner) => (Some(PreparedBridgeHandle { inner }), None),
                Err(refusal) => (None, Some(refusal_json(&refusal))),
            })
        })
    }
}

#[pymethods]
impl BridgedClaimHandle {
    /// The derivation, its identities, assumptions and provenance, as JSON.
    fn summary_json(&self) -> String {
        bridged_json(self.inner.bridged()).to_string()
    }

    /// The source claim as the derivation saw it, as JSON.
    fn source_json(&self) -> String {
        source_json(self.inner.source_claim()).to_string()
    }

    /// The refusal when a consumer requires another kind of object.
    fn require_value_kind(&self, kind: &str) -> PyResult<Option<String>> {
        crate::catch_ffi(|| {
            let kind = parse_requested_kind(kind)?;
            Ok(self.inner.require_value_kind(kind).err().map(|r| refusal_json(&r)))
        })
    }

    /// The propagated variance and mean of the bridged value as JSON, or the typed
    /// refusal naming the declaration that is missing.
    fn propagated_uncertainty(&self) -> (Option<String>, Option<String>) {
        match self.inner.propagated_uncertainty() {
            Ok(propagation) => (Some(propagation_json(propagation).to_string()), None),
            Err(refusal) => (None, Some(refusal_json(&refusal))),
        }
    }

    /// The typed refusal of an unscoped request: no level named, or a posterior or
    /// joint law.
    fn interval(&self) -> String {
        match self.inner.interval() {
            Err(refusal) => refusal_json(&refusal),
            Ok(()) => String::new(),
        }
    }

    /// The interval of the bridged value at `level` as JSON, or the typed refusal.
    #[pyo3(signature = (level, *, seed=0, cancel=None))]
    fn bridged_interval(
        &self,
        level: f64,
        seed: u64,
        cancel: Option<crate::PyCancellationToken>,
    ) -> (Option<String>, Option<String>) {
        let ctx = crate::transport_common::execution_context(seed, None, cancel);
        match self.inner.bridged_interval_in(level, &ctx) {
            Ok(interval) => (
                Some(
                    json!({
                        "lower": interval.lower,
                        "upper": interval.upper,
                        "level": interval.level,
                        "source_value": interval.source_value,
                        "value": interval.value,
                        "source_standard_error": interval.source_standard_error,
                        "standard_error": interval.standard_error,
                        "degrees_of_freedom": interval.degrees_of_freedom,
                        "mapping": interval.mapping.as_str(),
                        "construction": interval.construction,
                        "supported_by": interval.supported_by,
                        "coverage_record": interval.coverage_record,
                        "calibration_sha": interval.calibration_sha,
                        "calibration": serde_json::to_value(&interval.calibration).unwrap_or_default(),
                        "measurement": crate::measurement_api::measurement_value(
                            &interval.measurement()
                        ),
                        "assumptions": interval.assumptions,
                    })
                    .to_string(),
                ),
                None,
            ),
            Err(refusal) => (None, Some(refusal_json(&refusal))),
        }
    }

    /// Applicability of the derived claim given the source's standing.
    #[pyo3(signature = (source_withdrawn, source_superseded, current_snapshot=None))]
    fn freshness_json(
        &self,
        source_withdrawn: bool,
        source_superseded: bool,
        current_snapshot: Option<&str>,
    ) -> PyResult<String> {
        crate::catch_ffi(|| {
            let current = current_snapshot_of(current_snapshot)?;
            Ok(freshness_of(
                self.inner.source_claim(),
                self.inner.bridged(),
                current,
                source_withdrawn,
                source_superseded,
            ))
        })
    }

    /// The artifact bytes and identity, or the refusal.
    fn export(&self, py: Python<'_>, artifact_id: &str) -> Exported {
        match py.detach(|| self.inner.export(artifact_id)) {
            Ok(done) => sealed_export(py, done),
            Err(refusal) => (None, Some(refusal_json(&refusal))),
        }
    }
}

#[pymethods]
impl ConsumedBridgeHandle {
    /// The replayed derivation, the reduced source claim and the artifact
    /// identity, as JSON.
    fn summary_json(&self) -> String {
        let mut summary = bridged_json(&self.inner.bridged);
        summary["source"] = source_json(&self.inner.source);
        summary["identity"] = json!(self.inner.identity);
        summary.to_string()
    }

    /// The source claim as the bridge saw it, as JSON.
    fn source_json(&self) -> String {
        source_json(&self.inner.source).to_string()
    }

    /// The refusal when a consumer requires another kind of object.
    fn require_value_kind(&self, kind: &str) -> PyResult<Option<String>> {
        crate::catch_ffi(|| {
            let kind = parse_requested_kind(kind)?;
            Ok(self
                .inner
                .bridged
                .require_value_kind(kind)
                .err()
                .map(|refusal| external_refusal_json(&refusal)))
        })
    }

    /// The propagated variance and mean the replayed derivation carried as JSON, or the
    /// typed refusal naming what the stored bridge lacks.
    fn propagated_uncertainty(&self) -> (Option<String>, Option<String>) {
        match &self.inner.bridged.propagation {
            Some(propagation) => (Some(propagation_json(propagation).to_string()), None),
            None => (
                None,
                Some(external_refusal_json(&point_propagation_unavailable(
                    &self.inner.bridged.contract,
                    false,
                ))),
            ),
        }
    }

    /// Always the typed refusal: no interval, posterior or joint law.
    fn interval(&self) -> String {
        match self.inner.bridged.request_interval() {
            Err(refusal) => external_refusal_json(&refusal),
            Ok(()) => String::new(),
        }
    }

    /// Applicability of the derived claim given the source's standing.
    #[pyo3(signature = (source_withdrawn, source_superseded, current_snapshot=None))]
    fn freshness_json(
        &self,
        source_withdrawn: bool,
        source_superseded: bool,
        current_snapshot: Option<&str>,
    ) -> PyResult<String> {
        crate::catch_ffi(|| {
            let current = current_snapshot_of(current_snapshot)?;
            Ok(freshness_of(
                &self.inner.source,
                &self.inner.bridged,
                current,
                source_withdrawn,
                source_superseded,
            ))
        })
    }
}

// ---------------------------------------------------------------------------
// Entry points.
// ---------------------------------------------------------------------------

/// Check a bridge contract before any number is formed.
#[pyfunction]
fn scientific_bridge_prepare(contract_json: &str) -> PyResult<Prepared> {
    crate::catch_ffi(|| {
        let contract = parse_contract(&parse(contract_json, "bridge contract")?)?;
        Ok(match PreparedScientificBridge::prepare(contract) {
            Ok(inner) => (Some(PreparedBridgeHandle { inner }), None),
            Err(refusal) => (None, Some(refusal_json(&refusal))),
        })
    })
}

/// The identity of a contract declaration without checking its support.
#[pyfunction]
fn scientific_bridge_contract_identity(contract_json: &str) -> PyResult<String> {
    let contract = parse_contract(&parse(contract_json, "bridge contract")?)?;
    Ok(contract.identity().to_hex())
}

/// Independently consume a scientific bridge artifact by replaying its
/// derivation, against an artifact identity the consumer retained.
#[pyfunction]
#[pyo3(signature = (artifact, expected_identity=None))]
fn scientific_bridge_consume(
    artifact: &[u8],
    expected_identity: Option<&str>,
) -> (Option<ConsumedBridgeHandle>, Option<String>) {
    let artifact = match crate::bridge::family_input_io(artifact, BRIDGE_KIND) {
        Ok(family) => family,
        Err(error) => return (None, Some(container_refusal_json(&error))),
    };
    match consume_scientific_bridge_artifact(&artifact, expected_identity) {
        Ok(inner) => (Some(ConsumedBridgeHandle { inner }), None),
        Err(refusal) => (None, Some(refusal_json(&refusal))),
    }
}

// ---------------------------------------------------------------------------
// Bridges of distributions.
// ---------------------------------------------------------------------------

/// A bridge of draws whose contract was checked once.
#[pyclass(name = "PreparedDistributionBridgeHandle", skip_from_py_object)]
pub(crate) struct PreparedDistributionBridgeHandle {
    inner: PreparedScientificBridgeDistribution,
}

/// A sampling-law mapping lowered to the causal compiler.
#[pyclass(name = "CompiledSamplingBridgeHandle", skip_from_py_object)]
struct CompiledSamplingBridgeHandle {
    inner: antecedent::analysis::kernel_programs::sampling_bridge::CompiledSamplingBridge,
}

fn sampling_outcome<T>(
    result: Result<T, antecedent::analysis::kernel_programs::sampling_bridge::SamplingBridgeError>,
) -> PyResult<(Option<T>, Option<String>)> {
    use antecedent::analysis::kernel_programs::sampling_bridge::SamplingBridgeError as Error;
    match result {
        Ok(value) => Ok((Some(value), None)),
        Err(Error::Scientific(failure)) => Ok((None, Some(refusal_json(&failure)))),
        Err(Error::NotSupported(failure)) => Ok((
            None,
            Some(
                crate::bridge::RefusalJson::new(
                    failure.code(),
                    "scientific_bridge",
                    failure.detail,
                    &failure.to_string(),
                )
                .json(),
            ),
        )),
        Err(Error::Artifact(antecedent::io::IoError::Admission(failure))) => {
            Err(crate::CausalResourceError::new_err(failure.to_string()))
        }
        Err(Error::Artifact(failure)) => Err(crate::serialization_err(failure.to_string())),
        Err(Error::Compile(failure)) => Err(crate::value_err(failure.to_string())),
    }
}

#[pymethods]
impl CompiledSamplingBridgeHandle {
    fn plan_json(&self) -> String {
        self.inner.plan_view().to_json().to_string()
    }
    fn program_identity(&self) -> String {
        self.inner.lowered().identity().to_hex()
    }
    fn unit_support(&self) -> Option<String> {
        crate::errors::unit_support_json(&self.inner.plan_view())
    }

    #[pyo3(signature = (*, seed=1, threads=None, cancel=None, memory_bytes=None))]
    fn execute(
        &self,
        py: Python<'_>,
        seed: u64,
        threads: Option<u32>,
        cancel: Option<crate::PyCancellationToken>,
        memory_bytes: Option<crate::bridge::Limit<u64>>,
    ) -> PyResult<DerivedDistribution> {
        let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
        let ctx = crate::chain_decision_api::context(seed, threads, cancel, memory_bytes);
        crate::detach_catch(py, || {
            let result = self.inner.execute(&ctx);
            if ctx.cancellation.is_cancelled() {
                return Err(crate::CausalCancelledError::new_err(
                    "sampling bridge execution cancelled",
                ));
            }
            sampling_outcome(
                result.map(|inner| BridgedDistributionHandle { inner, identity: None }),
            )
        })
    }
}

/// A bridged distribution: the derived claim and the aligned draw table.
#[pyclass(name = "BridgedDistributionHandle", skip_from_py_object)]
pub(crate) struct BridgedDistributionHandle {
    inner: ScientificBridgeDistributionResult,
    identity: Option<String>,
}

type DerivedDistribution = (Option<BridgedDistributionHandle>, Option<String>);
type PreparedDistribution = (Option<PreparedDistributionBridgeHandle>, Option<String>);

fn claim_kind_of(name: Option<&str>) -> PyResult<Option<ClaimKind>> {
    name.map(|name| {
        ClaimKind::from_name(name)
            .ok_or_else(|| crate::value_err(format!("unknown claim kind `{name}`")))
    })
    .transpose()
}

fn distribution_summary(result: &ScientificBridgeDistributionResult) -> Json {
    let inspection = result.inspect();
    let claim = result.claim();
    let envelope = result.envelope();
    json!({
        "kind": inspection.kind.as_str(),
        "mapping": inspection.mapping.as_str(),
        "value_kind": inspection.value_kind.as_str(),
        "n_draws": inspection.n_draws,
        "source_mean": inspection.source_mean,
        "source_variance": inspection.source_variance,
        "mean": inspection.mean,
        "variance": inspection.variance,
        "stream": inspection.stream,
        "alignment_identity": inspection.alignment_identity,
        "draws_digest": inspection.draws_digest,
        "source_claim_id": inspection.source_claim_id,
        "claim_id": inspection.claim_id,
        "contract_identity": inspection.contract_identity,
        "transported": inspection.transported,
        "reading": inspection.reading,
        "calibration": "not_measured",
        "units": envelope.outcome_units.as_deref(),
        "domains": {
            "identification": envelope.domains.identification.as_str(),
            "support": envelope.domains.support.as_str(),
            "evaluated": envelope.domains.evaluated.as_str(),
        },
        "uncertainty_available": envelope.reasoning.uncertainty.is_available(),
        "evidence": envelope.evidence.iter().map(ToString::to_string).collect::<Vec<_>>(),
        "unresolved": claim.receipt.unresolved.iter().map(ToString::to_string).collect::<Vec<_>>(),
        "unavailable": inspection.unavailable,
        "provenance": claim.provenance.nodes.iter().map(|node| json!({
            "artifact_id": node.artifact_id.to_string(),
            "operation": node.operation.to_string(),
            "parents": node.parents.iter().map(ToString::to_string).collect::<Vec<_>>(),
        })).collect::<Vec<_>>(),
        "contract": contract_json(&claim.contract),
        "bridged_column": result.bridged().column(),
    })
}

fn distribution_freshness(
    result: &ScientificBridgeDistributionResult,
    current: Option<SemanticDigest>,
    withdrawn: bool,
    superseded: bool,
) -> String {
    let source = result.bridged().source_envelope();
    let standing =
        source.freshness(current, current, superseded.then_some(source.claim_id), withdrawn, true);
    let derived = result.freshness(&standing);
    json!({
        "historically_valid": derived.historically_valid,
        "currently_applicable": derived.currently_applicable,
    })
    .to_string()
}

#[pymethods]
impl PreparedDistributionBridgeHandle {
    /// The checked contract as a declaration.
    fn contract_json(&self) -> String {
        contract_json(self.inner.contract()).to_string()
    }

    /// The identity of the contract.
    fn contract_identity(&self) -> String {
        self.inner.contract_identity().to_hex()
    }

    /// Whether the bridge carries evidence from another scope under a premise.
    fn transported(&self) -> bool {
        self.inner.transported()
    }

    /// Bind the input distribution and stream to an inspectable causal program.
    #[pyo3(signature = (distribution, stream, claim_kind=None, *, seed=1, threads=None, cancel=None, memory_bytes=None))]
    #[allow(clippy::too_many_arguments, reason = "shared Python execution controls")]
    fn compile_sampling(
        &self,
        py: Python<'_>,
        distribution: PyRef<'_, PyJointDistributionArtifact>,
        stream: u64,
        claim_kind: Option<&str>,
        seed: u64,
        threads: Option<u32>,
        cancel: Option<crate::PyCancellationToken>,
        memory_bytes: Option<crate::bridge::Limit<u64>>,
    ) -> PyResult<(Option<CompiledSamplingBridgeHandle>, Option<String>)> {
        let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
        let ctx = crate::chain_decision_api::context(seed, threads, cancel, memory_bytes);
        let source = distribution.inner().clone();
        let kind = claim_kind_of(claim_kind)?;
        crate::detach_catch(py, || {
            let result = self.inner.compile_sampling(source, kind, stream, &ctx);
            if ctx.cancellation.is_cancelled() {
                return Err(crate::CausalCancelledError::new_err(
                    "sampling bridge compilation cancelled",
                ));
            }
            sampling_outcome(result.map(|inner| CompiledSamplingBridgeHandle { inner }))
        })
    }

    /// Produce the bootstrap source using the same trial rows as the fitted mapping.
    #[pyo3(signature = (draws, seed, *, cancel=None))]
    fn shared_trial_bootstrap_source(
        &self,
        draws: usize,
        seed: u64,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<(Option<PyJointDistributionArtifact>, Option<String>)> {
        let ctx = crate::transport_common::execution_context(seed, None, cancel);
        crate::catch_ffi(|| {
            Ok(match self.inner.shared_trial_bootstrap_source_in(draws, seed, &ctx) {
                Ok(artifact) => {
                    (Some(PyJointDistributionArtifact { artifact, source_claim: None }), None)
                }
                Err(refusal) => (None, Some(refusal_json(&refusal))),
            })
        })
    }

    /// Bridge the draws of an aligned draw table, or the refusal.
    #[pyo3(signature = (distribution, seed, claim_kind=None, *, cancel=None))]
    fn derive(
        &self,
        distribution: PyRef<'_, PyJointDistributionArtifact>,
        seed: u64,
        claim_kind: Option<&str>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<DerivedDistribution> {
        let ctx = crate::transport_common::execution_context(seed, None, cancel);
        crate::catch_ffi(|| {
            let kind = claim_kind_of(claim_kind)?;
            Ok(match self.inner.derive_in(distribution.inner(), kind, seed, &ctx) {
                Ok(inner) => (Some(BridgedDistributionHandle { inner, identity: None }), None),
                Err(refusal) => (None, Some(refusal_json(&refusal))),
            })
        })
    }

    /// A prepared bridge for a replacement contract, re-checked in full.
    fn with_contract(&self, contract_json: &str) -> PyResult<PreparedDistribution> {
        crate::catch_ffi(|| {
            let contract = parse_contract(&parse(contract_json, "bridge contract")?)?;
            Ok(match self.inner.with_contract(contract) {
                Ok(inner) => (Some(PreparedDistributionBridgeHandle { inner }), None),
                Err(refusal) => (None, Some(refusal_json(&refusal))),
            })
        })
    }
}

#[pymethods]
impl BridgedDistributionHandle {
    /// The derivation, its identities, assumptions and provenance, as JSON.
    fn summary_json(&self) -> String {
        let mut summary = distribution_summary(&self.inner);
        // A bridge consumed from an artifact (it carries its identity) was published by no unit.
        let measurement = if self.identity.is_none() {
            self.inner.measurement()
        } else {
            antecedent::Measurement::without_unit()
        };
        summary["measurement"] = crate::measurement_api::measurement_value(&measurement);
        if let Some(identity) = &self.identity {
            summary["identity"] = json!(identity);
        }
        summary.to_string()
    }

    /// The bridged draw table: the source table with the bridged column in place
    /// of the source column, with the source table's alignment identity.
    fn distribution(&self) -> PyJointDistributionArtifact {
        PyJointDistributionArtifact {
            artifact: self.inner.distribution().clone(),
            source_claim: None,
        }
    }

    /// The source draw table, unchanged.
    fn source_distribution(&self) -> PyJointDistributionArtifact {
        PyJointDistributionArtifact { artifact: self.inner.source().clone(), source_claim: None }
    }

    /// The refusal when a consumer requires another kind of object.
    fn require_value_kind(&self, kind: &str) -> PyResult<Option<String>> {
        crate::catch_ffi(|| {
            let kind = parse_requested_kind(kind)?;
            Ok(self.inner.require_value_kind(kind).err().map(|r| refusal_json(&r)))
        })
    }

    /// The typed refusal of an unscoped request for an interval.
    fn interval(&self) -> String {
        match self.inner.interval() {
            Err(refusal) => refusal_json(&refusal),
            Ok(()) => String::new(),
        }
    }

    /// The interval of the bridged value at `level` as JSON, or the typed refusal.
    #[pyo3(signature = (level, *, seed=0, cancel=None))]
    fn bridged_interval(
        &self,
        level: f64,
        seed: u64,
        cancel: Option<crate::PyCancellationToken>,
    ) -> (Option<String>, Option<String>) {
        let ctx = crate::transport_common::execution_context(seed, None, cancel);
        match self.inner.bridged_interval_in(level, &ctx) {
            Ok(interval) => (
                Some(
                    json!({
                        "lower": interval.lower,
                        "upper": interval.upper,
                        "level": interval.level,
                        "source_value": interval.source_value,
                        "value": interval.value,
                        "source_standard_error": interval.source_standard_error,
                        "standard_error": interval.standard_error,
                        "degrees_of_freedom": interval.degrees_of_freedom,
                        "mapping": interval.mapping.as_str(),
                        "construction": interval.construction,
                        "supported_by": interval.supported_by,
                        "coverage_record": interval.coverage_record,
                        "calibration_sha": interval.calibration_sha,
                        "calibration": serde_json::to_value(&interval.calibration).unwrap_or_default(),
                        "measurement": crate::measurement_api::measurement_value(
                            &interval.measurement()
                        ),
                        "assumptions": interval.assumptions,
                    })
                    .to_string(),
                ),
                None,
            ),
            Err(refusal) => (None, Some(refusal_json(&refusal))),
        }
    }

    /// The bridge as a propagation-chain stage: the sources it reads, the stage,
    /// the reading its output takes and the target's scientific coordinate, as
    /// JSON in the chain record's wire shape.
    fn chain_stage_json(&self, stage_id: &str) -> (Option<String>, Option<String>) {
        match self.inner.chain_stage(stage_id) {
            Ok(parts) => (
                serde_json::to_string(&json!({
                    "sources": parts.sources,
                    "stage": parts.stage,
                    "reading": parts.reading.as_str(),
                    "output_quantity": parts.output_quantity,
                }))
                .ok(),
                None,
            ),
            Err(refusal) => (None, Some(refusal_json(&refusal))),
        }
    }

    /// Applicability of the derived claim given the source's standing.
    #[pyo3(signature = (source_withdrawn, source_superseded, current_snapshot=None))]
    fn freshness_json(
        &self,
        source_withdrawn: bool,
        source_superseded: bool,
        current_snapshot: Option<&str>,
    ) -> PyResult<String> {
        let current = current_snapshot_of(current_snapshot)?;
        Ok(distribution_freshness(&self.inner, current, source_withdrawn, source_superseded))
    }

    /// The artifact bytes and identity, or the refusal.
    fn export(&self, py: Python<'_>, artifact_id: &str) -> Exported {
        match py.detach(|| self.inner.export(artifact_id)) {
            Ok(done) => sealed_export(py, done),
            Err(refusal) => (None, Some(refusal_json(&refusal))),
        }
    }
}

/// Check a bridge contract whose source is the draws of a posterior or a
/// predictive law.
#[pyfunction]
fn scientific_bridge_distribution_prepare(contract_json: &str) -> PyResult<PreparedDistribution> {
    crate::catch_ffi(|| {
        let contract = parse_contract(&parse(contract_json, "bridge contract")?)?;
        Ok(match PreparedScientificBridgeDistribution::prepare(contract) {
            Ok(inner) => (Some(PreparedDistributionBridgeHandle { inner }), None),
            Err(refusal) => (None, Some(refusal_json(&refusal))),
        })
    })
}

/// Independently consume a bridge-of-draws artifact by mapping its stored draws
/// again, against an artifact identity the consumer retained.
#[pyfunction]
#[pyo3(signature = (artifact, expected_identity=None))]
fn scientific_bridge_distribution_consume(
    artifact: &[u8],
    expected_identity: Option<&str>,
) -> DerivedDistribution {
    let artifact = match crate::bridge::family_input_io(artifact, BRIDGE_KIND) {
        Ok(family) => family,
        Err(error) => return (None, Some(container_refusal_json(&error))),
    };
    match consume_scientific_bridge_distribution_artifact(&artifact, expected_identity) {
        Ok(consumed) => (
            Some(BridgedDistributionHandle {
                inner: consumed.bridged.into(),
                identity: Some(consumed.identity),
            }),
            None,
        ),
        Err(refusal) => (None, Some(refusal_json(&refusal))),
    }
}

/// Which shape a scientific bridge artifact has, `point` or `draws`.
#[pyfunction]
fn scientific_bridge_shape(artifact: &[u8]) -> (Option<String>, Option<String>) {
    let artifact = match crate::bridge::family_input_io(artifact, BRIDGE_KIND) {
        Ok(family) => family,
        Err(error) => return (None, Some(container_refusal_json(&error))),
    };
    match scientific_bridge_artifact_shape(&artifact) {
        Ok(shape) => (Some(shape.to_owned()), None),
        Err(refusal) => (None, Some(refusal_json(&refusal))),
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    image_api::register(module)?;
    module.add_function(wrap_pyfunction!(finite_joint_decision_produce, module)?)?;
    module.add_function(wrap_pyfunction!(finite_joint_decision_consume, module)?)?;
    module.add_function(wrap_pyfunction!(joint_participant_decision_produce, module)?)?;
    module.add_function(wrap_pyfunction!(joint_participant_decision_consume, module)?)?;
    module.add_class::<PreparedBridgeHandle>()?;
    module.add_class::<BridgedClaimHandle>()?;
    module.add_class::<ConsumedBridgeHandle>()?;
    module.add_class::<PreparedDistributionBridgeHandle>()?;
    module.add_class::<CompiledSamplingBridgeHandle>()?;
    module.add_class::<BridgedDistributionHandle>()?;
    module.add_function(wrap_pyfunction!(scientific_bridge_prepare, module)?)?;
    module.add_function(wrap_pyfunction!(scientific_bridge_contract_identity, module)?)?;
    module.add_function(wrap_pyfunction!(scientific_bridge_consume, module)?)?;
    module.add_function(wrap_pyfunction!(scientific_bridge_distribution_prepare, module)?)?;
    module.add_function(wrap_pyfunction!(scientific_bridge_distribution_consume, module)?)?;
    module.add_function(wrap_pyfunction!(scientific_bridge_shape, module)?)?;
    Ok(())
}

fn parse_requested_kind(kind: &str) -> PyResult<ValueKind> {
    ValueKind::from_name(kind)
        .ok_or_else(|| crate::value_err(format!("unknown value kind `{kind}`")))
}

#[cfg(test)]
mod compact_refusal_caller_tests {
    #[test]
    fn kind_parse_keeps_names_and_unknown_text() {
        use pyo3::prelude::*;

        pyo3::Python::initialize();
        assert_eq!(super::parse_requested_kind("mean").unwrap(), super::ValueKind::Mean);
        pyo3::Python::attach(|py| {
            let error = super::parse_requested_kind("unknown\nkind").unwrap_err();
            assert_eq!(
                error.value(py).str().unwrap().to_str().unwrap(),
                "unknown value kind `unknown\nkind`"
            );
        });
    }

    #[test]
    fn source_claim_parser_preserves_optional_program_and_rejects_malformed_identities() {
        use antecedent::contract::{ClaimKind, DomainStatus};
        use antecedent::scientific::SemanticDigest;
        use pyo3::prelude::*;

        Python::initialize();
        let mut claim = serde_json::json!({
            "claim_id": "11".repeat(32),
            "kind": "point",
            "value": 0.25,
            "units": "probability",
            "identities": {
                "target": "22".repeat(32),
                "identification": "33".repeat(32),
                "inference_binding": "44".repeat(32),
                "observation": "55".repeat(32),
                "data_snapshot": "66".repeat(32),
                "program": "77".repeat(32)
            },
            "evaluated": "evaluated",
            "evidence": ["trial-a"],
            "execution": "88".repeat(32)
        });
        let parsed = super::parse_claim(&claim).unwrap();
        assert_eq!(parsed.claim_id, SemanticDigest::from_bytes([0x11; 32]), "source_claim_id");
        assert_eq!(
            parsed.identities.program,
            Some(SemanticDigest::from_bytes([0x77; 32])),
            "source_claim_program"
        );
        assert_eq!(
            parsed.identities.target,
            SemanticDigest::from_bytes([0x22; 32]),
            "source_claim_target"
        );
        assert_eq!(parsed.identities.identification, SemanticDigest::from_bytes([0x33; 32]));
        assert_eq!(parsed.identities.identification_product, None);
        assert_eq!(parsed.identities.inference_binding, SemanticDigest::from_bytes([0x44; 32]));
        assert_eq!(parsed.identities.observation, SemanticDigest::from_bytes([0x55; 32]));
        assert_eq!(parsed.identities.data_snapshot, SemanticDigest::from_bytes([0x66; 32]));
        assert_eq!(parsed.outcome_units.as_deref(), Some("probability"));
        assert_eq!(parsed.kind, ClaimKind::Point);
        assert_eq!(parsed.value, Some(0.25));
        assert_eq!(parsed.domains.evaluated, DomainStatus::Evaluated);
        assert_eq!(parsed.execution, Some(SemanticDigest::from_bytes([0x88; 32])));
        assert_eq!(parsed.evidence[0].as_ref(), "trial-a");

        // The program layer is optional in SourceClaim; absence is carried as absence.
        claim["identities"].as_object_mut().unwrap().remove("program");
        assert_eq!(
            super::parse_claim(&claim).unwrap().identities.program,
            None,
            "source_claim_missing_program"
        );
        claim["identities"]["program"] = serde_json::Value::Null;
        assert_eq!(
            super::parse_claim(&claim).unwrap().identities.program,
            None,
            "source_claim_null_program"
        );
        claim["identities"]["program"] = serde_json::json!("99".repeat(32));
        claim["identities"]["identification_product"] = serde_json::json!("aa".repeat(32));
        assert_eq!(
            super::parse_claim(&claim).unwrap().identities.identification_product,
            Some(SemanticDigest::from_bytes([0xaa; 32]))
        );
        assert_eq!(
            super::parse_claim(&claim).unwrap().identities.program,
            Some(SemanticDigest::from_bytes([0x99; 32])),
            "source_claim_distinct_program"
        );
        Python::attach(|py| {
            claim["identities"]["program"] = serde_json::json!("bad");
            let error = super::parse_claim(&claim).unwrap_err();
            assert_eq!(
                error.value(py).to_string(),
                "identity `program` must be 64 hexadecimal characters",
                "source_claim_bad_program"
            );
            claim["identities"].as_object_mut().unwrap().remove("target");
            claim["identities"]["program"] = serde_json::Value::Null;
            let error = super::parse_claim(&claim).unwrap_err();
            assert_eq!(
                error.value(py).to_string(),
                "identity `target` is required",
                "source_claim_missing_target"
            );
        });
    }

    use super::{ScientificBridgeRefusal, external_refusal_json, refusal_json};
    use antecedent::contract::ExternalRefusal;

    #[test]
    fn scientific_native_and_external_refusals_keep_distinct_fields() {
        let native = ScientificBridgeRefusal {
            code: "invalid_argument",
            detail: "scientific_bridge.example".into(),
            message: "invalid input".into(),
            remedy: Some(String::new()),
        };
        assert_eq!(refusal_json(&native), serde_json::json!({"code":"invalid_argument", "stage":"scientific_bridge", "detail":"scientific_bridge.example", "message":"invalid input", "offending":null, "remedy":""}).to_string());
        let external =
            ExternalRefusal::new("invalid_argument", "other", "scientific_bridge.example")
                .with_offending("field")
                .with_remedy("retry");
        assert_eq!(external_refusal_json(&external), serde_json::json!({"code":"invalid_argument", "stage":"scientific_bridge", "detail":"scientific_bridge.example", "message":"retry", "offending":"field", "remedy":"retry"}).to_string());
    }
}
