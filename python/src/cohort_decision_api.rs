//! Bounded Python bridge for the cohort-mean treatment-contrast decision source.
//!
//! Python declares a cohort (named feature rows, identities, weights, population) and the
//! bytes of a retained model: an exported analysis result or a compact export. Every number,
//! the support check, the identity, the artifact and every refusal are Rust's; Python never
//! supplies a prediction. A refusal comes back as structured JSON for the Python layer to
//! raise as its own exception type.
//!
//! The source answers the expectation of an affine utility of one cohort-mean contrast and
//! nothing else. The model-based standard error of a linear compact model is a labelled,
//! uncalibrated diagnostic and never an interval.

use antecedent::analysis::cohort_decision::{
    CohortBinding, CohortDecisionSource, CohortExpectation, CohortOptions, CohortRefusal,
    CovariateShiftDeclaration, FittedEffectModel, LawRequest, cohort_forward_claim,
    cohort_mean_source, evaluate_cohort_decision_in,
};
use antecedent::analysis::transported_cohort::{
    SelectionShiftDeclaration, TRANSPORTED_POINT_SCOPE, TransportRefusal, TransportedCohort,
    TransportedRequest, transport_cohort_effect_from_result, verify_cohort_transport,
};
use antecedent::design::composition_boundary::SupportPolicy;
use antecedent::design::decision_artifact::contract_from_json_refusal_within;
use antecedent::io::quantity_wire::ScientificQuantityWire;
use pyo3::prelude::*;

use crate::bridge::{RefusalJson, check_declared_size, external_refusal_json};
use crate::composition_api::{boundary_refusal, parse_support, parse_unsupported, supported_json};
use crate::{detach_catch, value_err_code};

type BuildPayload = (Option<String>, Option<Vec<u8>>, Option<String>);
type ConsumePayload = (Option<String>, Option<String>);

mod compiled;
mod transported;

/// The family kind a cohort decision source is saved under.
const SOURCE_KIND: &str = "cohort_decision_source_v1";
/// The family kind of the exported analysis result a cohort model is read from.
const MODEL_KIND: &str = "analysis_result";
/// The family kind of the exported compact export a cohort model is read from.
const COMPACT_MODEL_KIND: &str = "compact_runtime_export_v1";

fn invalid_argument(message: String) -> PyErr {
    value_err_code(antecedent::reason::reason_code!("invalid_argument"), message)
}

fn refusal_json(error: &CohortRefusal, stage: &'static str) -> String {
    RefusalJson::new(error.code, stage, error.detail, &error.to_string())
        .offending(Some(&error.subject))
        .remedy(Some(error.remedy))
        .json()
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ShiftJson {
    source_population: String,
    target_population: String,
    invariant_modifiers: Vec<String>,
}

#[derive(serde::Deserialize, Default)]
#[serde(deny_unknown_fields, default)]
struct OptionsJson {
    shift: Option<ShiftJson>,
    expected_contrast_regime: Option<String>,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ExpectationJson {
    identity: String,
    #[serde(default)]
    parent_claim: Option<String>,
    #[serde(default)]
    population_id: Option<String>,
    #[serde(default)]
    outcome_units: Option<String>,
    #[serde(default)]
    contrast_regime: Option<String>,
    #[serde(default)]
    cohort_digest: Option<String>,
}

/// Which retained model the bytes are.
#[derive(serde::Deserialize)]
#[serde(rename_all = "snake_case")]
enum ModelKind {
    AnalysisResult,
    CompactExport,
}

fn check_size(text: &str, what: &str) -> PyResult<()> {
    check_declared_size(text, what)
}

fn parse_cohort(text: &str) -> PyResult<Result<CohortBinding, CohortRefusal>> {
    check_size(text, "cohort")?;
    let cohort: CohortBinding =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(text)?)
            .map_err(|e| invalid_argument(format!("cohort_decision.invalid_request: {e}")))?;
    Ok(cohort.validate().map(|()| cohort))
}

fn options_of(text: &str) -> PyResult<CohortOptions> {
    check_size(text, "cohort options")?;
    let parsed: OptionsJson = crate::bridge::from_str_bounded(crate::bridge::admit_text(text)?)
        .map_err(|e| invalid_argument(format!("cohort_decision.invalid_request: {e}")))?;
    Ok(CohortOptions {
        shift: parsed.shift.map(|s| {
            let modifiers: Vec<&str> = s.invariant_modifiers.iter().map(String::as_str).collect();
            CovariateShiftDeclaration::new(&s.source_population, &s.target_population, &modifiers)
        }),
        expected_contrast_regime: parsed.expected_contrast_regime,
    })
}

fn summary(source: &CohortDecisionSource) -> serde_json::Value {
    let mean = cohort_mean_source(source);
    let quantity = ScientificQuantityWire::from(source.quantity());
    let standard_error = source.uncalibrated_standard_error().map(|d| {
        serde_json::json!({
            "value": d.value, "basis": d.basis, "scope": d.scope, "calibration": d.calibration,
        })
    });
    serde_json::json!({
        "identity": source.identity(),
        "model_identity": source.model().identity(),
        "parent_claim": source.model().parent().claim_id,
        "is_native": source.is_native(),
        "provider_id": source.provider_id(),
        "outcome_units": source.outcome_units(),
        "cohort_digest": source.cohort().digest(),
        "population_id": source.cohort().population_id(),
        "feature_names": source.model().feature_names(),
        "mean_contrast": source.mean_contrast(),
        "row_contrasts": source.row_contrasts(),
        "quantity": quantity,
        "mean_source": {
            "coordinates": [quantity],
            "means": mean.means,
            "provider_id": mean.provider_id,
            "snapshot_id": mean.snapshot_id,
            "causal_contract_id": mean.causal_contract_id,
            "rng_id": mean.rng_id,
        },
        "support": source.support(),
        "support_status": source.support_status().as_str(),
        "uncalibrated_standard_error": standard_error,
        "shift": source.shift(),
        "assumptions": source.assumptions(),
    })
}

/// Bind a cohort to a retained model and issue the source:
/// `(summary json, artifact bytes, refusal json)`.
///
/// `model_kind` is `analysis_result` (the exported parent result) or `compact_export`;
/// `expected_model` is the claim (analysis result) or export identity the caller retained.
#[pyfunction]
#[pyo3(signature = (model_kind, model_bytes, expected_model, cohort_json, outcome_units, options_json, artifact_id))]
#[allow(
    clippy::too_many_arguments,
    reason = "one flat native entry mirroring the Rust facade call"
)]
fn build_cohort_decision_source(
    py: Python<'_>,
    model_kind: &str,
    model_bytes: &[u8],
    expected_model: Option<String>,
    cohort_json: &str,
    outcome_units: &str,
    options_json: &str,
    artifact_id: &str,
) -> PyResult<BuildPayload> {
    let kind: ModelKind = serde_json::from_value(serde_json::Value::String(model_kind.to_owned()))
        .map_err(|_| invalid_argument("cohort_decision.invalid_request: model_kind".to_owned()))?;
    let cohort = match parse_cohort(cohort_json)? {
        Ok(cohort) => cohort,
        Err(error) => return Ok((None, None, Some(refusal_json(&error, "bind")))),
    };
    let options = options_of(options_json)?;
    let units = outcome_units.to_owned();
    let artifact_id = artifact_id.to_owned();
    let ctx = crate::execution_api::context(0);
    let model_bytes = crate::bridge::family_input(
        model_bytes,
        match kind {
            ModelKind::AnalysisResult => MODEL_KIND,
            ModelKind::CompactExport => COMPACT_MODEL_KIND,
        },
    )?;
    let model_bytes = model_bytes.as_slice();
    detach_catch(py, move || {
        let model = match kind {
            ModelKind::AnalysisResult => match &expected_model {
                Some(claim) => FittedEffectModel::load_expecting(model_bytes, claim),
                None => FittedEffectModel::load(model_bytes),
            },
            ModelKind::CompactExport => {
                use antecedent::analysis::compact_export::{CompactExport, ExportLimits};
                let Some(identity) = &expected_model else {
                    return Ok((
                        None,
                        None,
                        Some(refusal_json(
                            &CohortRefusal {
                                code: antecedent::reason::reason_code!("invalid_argument"),
                                detail: antecedent::reason::reason_details::cohort_decision::FITTED_MODEL_INVALID,
                                subject: "expected_identity".to_owned(),
                                remedy: "retain the compact export identity and supply it",
                            },
                            "bind",
                        )),
                    ));
                };
                match CompactExport::consume(model_bytes, &ExportLimits::default(), identity) {
                    Ok(export) => FittedEffectModel::from_compact_export(&export),
                    Err(error) => Err(CohortRefusal {
                        code: error.code,
                        detail:
                            antecedent::reason::reason_details::cohort_decision::FITTED_MODEL_INVALID,
                        subject: format!("{}: {}", error.detail, error.subject),
                        remedy: "re-export the model from its producer",
                    }),
                }
            }
        };
        let built = model
            .and_then(|model| model.decision_source(&cohort, &units, &options, &ctx))
            .and_then(|source| {
                let bytes = source.to_bytes(&artifact_id)?;
                Ok((source, bytes))
            });
        match built {
            Ok((source, bytes)) => {
                // The container's family identity is the source identity a consumer retains.
                match crate::bridge::family_output_io(
                    SOURCE_KIND,
                    &serde_json::json!(source.identity()),
                    &bytes,
                ) {
                    Ok(container) => {
                        Ok((Some(summary(&source).to_string()), Some(container), None))
                    }
                    Err(error) => Ok((
                        None,
                        None,
                        Some(crate::transported_response_api::cohort_container_refusal_json(
                            &error,
                        )),
                    )),
                }
            }
            Err(error) => Ok((None, None, Some(refusal_json(&error, "bind")))),
        }
    })
}

/// Independently replay an artifact under the retained expectation:
/// `(summary json, refusal json)`.
#[pyfunction]
fn consume_cohort_decision_source(
    py: Python<'_>,
    artifact: &[u8],
    expectation_json: &str,
) -> PyResult<ConsumePayload> {
    check_size(expectation_json, "cohort expectation")?;
    let parsed: ExpectationJson =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(expectation_json)?)
            .map_err(|e| invalid_argument(format!("cohort_decision.invalid_request: {e}")))?;
    let expectation = CohortExpectation {
        identity: parsed.identity,
        parent_claim: parsed.parent_claim,
        population_id: parsed.population_id,
        outcome_units: parsed.outcome_units,
        contrast_regime: parsed.contrast_regime,
        cohort_digest: parsed.cohort_digest,
    };
    let artifact = match crate::bridge::family_input_io(artifact, SOURCE_KIND) {
        Ok(artifact) => artifact,
        Err(error) => {
            return Ok((
                None,
                Some(crate::transported_response_api::cohort_container_refusal_json(&error)),
            ));
        }
    };
    let artifact = artifact.as_slice();
    detach_catch(py, move || {
        match antecedent::analysis::cohort_decision::consume_cohort_decision_source(
            artifact,
            &expectation,
        ) {
            Ok(source) => Ok((Some(summary(&source).to_string()), None)),
            Err(error) => Ok((None, Some(refusal_json(&error, "consume")))),
        }
    })
}

/// The cohort digest and validation of a declared cohort: `(digest, refusal json)`.
#[pyfunction]
fn validate_cohort_binding(cohort_json: &str) -> PyResult<ConsumePayload> {
    Ok(match parse_cohort(cohort_json)? {
        Ok(cohort) => (Some(cohort.digest()), None),
        Err(error) => (None, Some(refusal_json(&error, "bind"))),
    })
}

/// Normalize raw weights explicitly: `(weights json, refusal json)`.
#[pyfunction]
fn normalize_cohort_weights(weights: Vec<f64>) -> ConsumePayload {
    match CohortBinding::normalize_weights(&weights) {
        Ok(w) => (Some(serde_json::json!(w).to_string()), None),
        Err(error) => (None, Some(refusal_json(&error, "bind"))),
    }
}

/// The typed refusal of a request the cohort mean cannot answer, with its remedy.
/// `kind` is `probability`, `quantile`, `nonlinear_utility`, `joint_law` or `interval`.
#[pyfunction]
fn cohort_decision_law_refusal(kind: &str) -> PyResult<String> {
    let request = match kind {
        "probability" => LawRequest::Probability,
        "quantile" => LawRequest::Quantile,
        "nonlinear_utility" => LawRequest::NonlinearUtility,
        "joint_law" => LawRequest::JointLaw,
        "interval" => LawRequest::Interval,
        other => {
            return Err(invalid_argument(format!("cohort_decision.invalid_request: kind {other}")));
        }
    };
    let mut refusal = request.refusal();
    kind.clone_into(&mut refusal.subject);
    Ok(refusal_json(&refusal, "evaluate"))
}

/// Whether a replayed source may serve as an inverse-query forward claim:
/// `(mean source json, refusal json)`. A source built under a declared shift is refused.
#[pyfunction]
fn cohort_decision_forward_claim(
    py: Python<'_>,
    artifact: &[u8],
    expectation_json: &str,
) -> PyResult<ConsumePayload> {
    check_size(expectation_json, "cohort expectation")?;
    let parsed: ExpectationJson =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(expectation_json)?)
            .map_err(|e| invalid_argument(format!("cohort_decision.invalid_request: {e}")))?;
    let expectation = CohortExpectation {
        identity: parsed.identity,
        parent_claim: parsed.parent_claim,
        population_id: parsed.population_id,
        outcome_units: parsed.outcome_units,
        contrast_regime: parsed.contrast_regime,
        cohort_digest: parsed.cohort_digest,
    };
    let artifact = match crate::bridge::family_input_io(artifact, SOURCE_KIND) {
        Ok(artifact) => artifact,
        Err(error) => {
            return Ok((
                None,
                Some(crate::transported_response_api::cohort_container_refusal_json(&error)),
            ));
        }
    };
    let artifact = artifact.as_slice();
    detach_catch(py, move || {
        let source = match antecedent::analysis::cohort_decision::consume_cohort_decision_source(
            artifact,
            &expectation,
        ) {
            Ok(source) => source,
            Err(error) => return Ok((None, Some(refusal_json(&error, "consume")))),
        };
        match cohort_forward_claim(&source) {
            Ok(_) => Ok((Some(summary(&source)["mean_source"].to_string()), None)),
            Err(error) => Ok((None, Some(refusal_json(&error, "evaluate")))),
        }
    })
}

/// Decide a contract on a replayed cohort-mean source under a support policy:
/// `(supported decision json, refusal json)`.
///
/// The source is replayed from `artifact` under `expectation_json` (every number recomputed),
/// then handed to the evaluator as one mean-source input, so an action whose cohort support is
/// weaker than `weakest_support` is unsupported and left out or refused per `unsupported`
/// (`compare_supported` or `require_all`). Only an affine utility of the cohort coordinate is
/// answered; every other criterion refuses.
#[pyfunction]
fn cohort_decision_evaluate(
    py: Python<'_>,
    contract_json: &str,
    artifact: &[u8],
    expectation_json: &str,
    unsupported: &str,
    weakest_support: &str,
) -> PyResult<ConsumePayload> {
    check_size(contract_json, "decision contract")?;
    check_size(expectation_json, "cohort expectation")?;
    let parsed: ExpectationJson =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(expectation_json)?)
            .map_err(|e| invalid_argument(format!("cohort_decision.invalid_request: {e}")))?;
    let expectation = CohortExpectation {
        identity: parsed.identity,
        parent_claim: parsed.parent_claim,
        population_id: parsed.population_id,
        outcome_units: parsed.outcome_units,
        contrast_regime: parsed.contrast_regime,
        cohort_digest: parsed.cohort_digest,
    };
    let policy = SupportPolicy {
        unsupported: parse_unsupported(unsupported)?,
        weakest_support: parse_support(weakest_support)?,
    };
    let contract = match contract_from_json_refusal_within(
        contract_json,
        &crate::transport_common::execution_context(0, None, None),
    ) {
        Ok(contract) => contract,
        Err(refusal) => return Ok((None, Some(external_refusal_json(&refusal)))),
    };
    let evaluation_ctx = crate::transport_common::execution_context(0, None, None);
    let artifact = match crate::bridge::family_input_io(artifact, SOURCE_KIND) {
        Ok(artifact) => artifact,
        Err(error) => {
            return Ok((
                None,
                Some(crate::transported_response_api::cohort_container_refusal_json(&error)),
            ));
        }
    };
    let artifact = artifact.as_slice();
    detach_catch(py, move || {
        let source = match antecedent::analysis::cohort_decision::consume_cohort_decision_source(
            artifact,
            &expectation,
        ) {
            Ok(source) => source,
            Err(error) => return Ok((None, Some(refusal_json(&error, "consume")))),
        };
        Ok(match evaluate_cohort_decision_in(&contract, &source, &policy, &evaluation_ctx) {
            Ok(decision) => (Some(supported_json(&decision).to_string()), None),
            Err(error) => (None, Some(boundary_refusal(&error))),
        })
    })
}

// ---------------------------------------------------------------------------
// Transported cohort mean under a declared selection-diagram premise.
// ---------------------------------------------------------------------------

fn transport_refusal_json(error: &TransportRefusal, stage: &'static str) -> String {
    RefusalJson::new(error.code, stage, error.detail, &error.to_string())
        .offending(Some(&error.subject))
        .remedy(Some(error.remedy))
        .json()
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct SelectionShiftJson {
    source_population: String,
    target_population: String,
    selection_node: String,
    selection_children: Vec<String>,
    effect_modifiers: Vec<String>,
}

fn selection_shift_of(text: Option<&str>) -> PyResult<Option<SelectionShiftDeclaration>> {
    let Some(text) = text else { return Ok(None) };
    check_size(text, "selection shift")?;
    let parsed: SelectionShiftJson =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(text)?)
            .map_err(|e| invalid_argument(format!("transported_effect.invalid_request: {e}")))?;
    let children: Vec<&str> = parsed.selection_children.iter().map(String::as_str).collect();
    let modifiers: Vec<&str> = parsed.effect_modifiers.iter().map(String::as_str).collect();
    Ok(Some(SelectionShiftDeclaration::new(
        &parsed.source_population,
        &parsed.target_population,
        &parsed.selection_node,
        &children,
        &modifiers,
    )))
}

fn transport_summary(transported: &TransportedCohort) -> serde_json::Value {
    let receipt = transported.receipt();
    let features: Vec<serde_json::Value> = receipt
        .overlap
        .features
        .iter()
        .map(|f| {
            serde_json::json!({
                "feature": f.feature,
                "source_lo": f.source_lo,
                "source_hi": f.source_hi,
                "target_lo": f.target_lo,
                "target_hi": f.target_hi,
                "rows_outside": f.rows_outside,
                "mass_outside": f.mass_outside,
                "disjoint": f.disjoint,
            })
        })
        .collect();
    serde_json::json!({
        "route": receipt.route,
        "identity": receipt.identity,
        "model_identity": receipt.model_identity,
        "parent_claim": receipt.parent_claim,
        "source_population": receipt.source_population,
        "target_population": receipt.target_population,
        "selection_node": receipt.selection_node,
        "selection_children": receipt.selection_children,
        "effect_modifiers": receipt.effect_modifiers,
        "cohort_digest": receipt.cohort_digest,
        "mean_contrast": transported.mean_contrast(),
        "row_contrasts": transported.row_contrasts(),
        "support": receipt.support,
        "inference": "point_only",
        "scope": TRANSPORTED_POINT_SCOPE,
        "assumptions": receipt.assumptions,
        "overlap": {
            "source_rows": receipt.overlap.source_rows,
            "rows_checked": receipt.overlap.rows_checked,
            "rows_outside": receipt.overlap.rows_outside,
            "mass_outside": receipt.overlap.mass_outside,
            "features": features,
        },
    })
}

/// `(transport summary json, decision source summary json, decision source artifact bytes,
/// refusal json)`.
type TransportBuildPayload = (Option<String>, Option<String>, Option<Vec<u8>>, Option<String>);

/// Carry the retained model of an exported analysis result to a cohort of another
/// population under a declared selection shift, and issue the existing decision source for
/// the same cohort. Every number, the overlap check, the identity and every refusal are
/// Rust's.
#[pyfunction]
#[pyo3(signature = (model_bytes, expected_claim, source_population, cohort_json, outcome_units, shift_json, artifact_id, *, threads=None, cancel=None, memory_bytes=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "one flat native entry mirroring the Rust facade call"
)]
fn transport_cohort_effect(
    py: Python<'_>,
    model_bytes: &[u8],
    expected_claim: Option<String>,
    source_population: &str,
    cohort_json: &str,
    outcome_units: &str,
    shift_json: Option<&str>,
    artifact_id: &str,
    threads: Option<u32>,
    cancel: Option<crate::PyCancellationToken>,
    memory_bytes: Option<crate::bridge::Limit<u64>>,
) -> PyResult<TransportBuildPayload> {
    let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
    let cohort = match parse_cohort(cohort_json)? {
        Ok(cohort) => cohort,
        Err(error) => return Ok((None, None, None, Some(refusal_json(&error, "bind")))),
    };
    let shift = selection_shift_of(shift_json)?;
    let source_population = source_population.to_owned();
    let units = outcome_units.to_owned();
    let artifact_id = artifact_id.to_owned();
    // Seed 0 is the seed this transport has always used. Threads, cancellation and memory
    // are the caller's; they do not enter the transported value.
    let ctx = crate::chain_decision_api::context(0, threads, cancel, memory_bytes);
    let model_bytes = crate::bridge::family_input(model_bytes, MODEL_KIND)?;
    let model_bytes = model_bytes.as_slice();
    detach_catch(py, move || {
        let transported = match transport_cohort_effect_from_result(
            model_bytes,
            expected_claim.as_deref(),
            &source_population,
            &cohort,
            shift.as_ref(),
            &ctx,
        ) {
            Ok(transported) => transported,
            Err(error) => {
                return Ok((None, None, None, Some(transport_refusal_json(&error, "transport"))));
            }
        };
        let source = match transported.decision_source(&units, &ctx) {
            Ok(source) => source,
            Err(error) => {
                return Ok((None, None, None, Some(transport_refusal_json(&error, "bind"))));
            }
        };
        match source.to_bytes(&artifact_id) {
            Ok(bytes) => {
                // The container's family identity is the source identity a consumer retains.
                match crate::bridge::family_output_io(
                    SOURCE_KIND,
                    &serde_json::json!(source.identity()),
                    &bytes,
                ) {
                    Ok(container) => Ok((
                        Some(transport_summary(&transported).to_string()),
                        Some(summary(&source).to_string()),
                        Some(container),
                        None,
                    )),
                    Err(error) => Ok((
                        None,
                        None,
                        None,
                        Some(crate::transported_response_api::cohort_container_refusal_json(
                            &error,
                        )),
                    )),
                }
            }
            Err(error) => Ok((None, None, None, Some(refusal_json(&error, "bind")))),
        }
    })
}

/// Re-run the transport from the retained inputs and require the retained identity:
/// `(transport summary json, refusal json)`.
#[pyfunction]
#[pyo3(signature = (model_bytes, expected_claim, source_population, cohort_json, shift_json, expected_identity))]
fn transport_cohort_effect_verify(
    py: Python<'_>,
    model_bytes: &[u8],
    expected_claim: Option<String>,
    source_population: &str,
    cohort_json: &str,
    shift_json: Option<&str>,
    expected_identity: &str,
) -> PyResult<ConsumePayload> {
    let cohort = match parse_cohort(cohort_json)? {
        Ok(cohort) => cohort,
        Err(error) => return Ok((None, Some(refusal_json(&error, "bind")))),
    };
    let shift = selection_shift_of(shift_json)?;
    let source_population = source_population.to_owned();
    let expected = expected_identity.to_owned();
    let ctx = crate::execution_api::context(0);
    let model_bytes = crate::bridge::family_input(model_bytes, MODEL_KIND)?;
    let model_bytes = model_bytes.as_slice();
    detach_catch(py, move || {
        match verify_cohort_transport(
            model_bytes,
            expected_claim.as_deref(),
            &source_population,
            &cohort,
            shift.as_ref(),
            &expected,
            &ctx,
        ) {
            Ok(transported) => Ok((Some(transport_summary(&transported).to_string()), None)),
            Err(error) => Ok((None, Some(transport_refusal_json(&error, "verify")))),
        }
    })
}

/// The composition-graph node a transported cohort value states under `key`, with the standing
/// of a point the library carried to another population (supported at the strongest label a
/// carried value states, no provider trust, no calibration record): `(node json, refusal json)`.
///
/// The transport is derived again from the retained inputs, so the node's identity is the
/// transported value's own identity and a changed model, cohort, declaration or population
/// recomputes it.
#[pyfunction]
#[pyo3(signature = (model_bytes, expected_claim, source_population, cohort_json, shift_json, key))]
fn transport_cohort_composition_node(
    py: Python<'_>,
    model_bytes: &[u8],
    expected_claim: Option<String>,
    source_population: &str,
    cohort_json: &str,
    shift_json: Option<&str>,
    key: &str,
) -> PyResult<ConsumePayload> {
    let cohort = match parse_cohort(cohort_json)? {
        Ok(cohort) => cohort,
        Err(error) => return Ok((None, Some(refusal_json(&error, "bind")))),
    };
    let shift = selection_shift_of(shift_json)?;
    let source_population = source_population.to_owned();
    let key = key.to_owned();
    let ctx = crate::execution_api::context(0);
    let model_bytes = crate::bridge::family_input(model_bytes, MODEL_KIND)?;
    let model_bytes = model_bytes.as_slice();
    detach_catch(py, move || {
        match transport_cohort_effect_from_result(
            model_bytes,
            expected_claim.as_deref(),
            &source_population,
            &cohort,
            shift.as_ref(),
            &ctx,
        ) {
            Ok(transported) => {
                let node = transported.composition_node(&key);
                let standing = transported.claim_standing();
                let mut wire = crate::composition_verification_api::node_wire(&node);
                wire["standing"] = serde_json::json!({
                    "support": match standing.support {
                        antecedent::analysis::composition_verification::SupportStanding::Supported =>
                            "supported",
                        antecedent::analysis::composition_verification::SupportStanding::Unsupported { .. } => "unsupported",
                    },
                    "trust": standing.trust.as_str(),
                    "calibration":
                        crate::composition_verification_api::calibration_wire(&standing.calibration),
                });
                Ok((Some(wire.to_string()), None))
            }
            Err(error) => Ok((None, Some(transport_refusal_json(&error, "transport")))),
        }
    })
}

/// The typed refusal of a request the transported cohort mean cannot answer, with its
/// remedy. `kind` is `interval` or `law`.
#[pyfunction]
fn transported_cohort_refusal(kind: &str) -> PyResult<String> {
    let request = match kind {
        "interval" => TransportedRequest::Interval,
        "law" => TransportedRequest::Law,
        other => {
            return Err(invalid_argument(format!(
                "transported_effect.invalid_request: kind {other}"
            )));
        }
    };
    Ok(transport_refusal_json(&request.refusal(), "evaluate"))
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct NativeFitJson {
    outcome_name: String,
    treatment_name: String,
    active: f64,
    control: f64,
    outcome_units: String,
    population_id: String,
    outcome: Vec<f64>,
    treatment: Vec<f64>,
    feature_names: Vec<String>,
    feature_units: Vec<String>,
    features: Vec<Vec<f64>>,
}

fn quantity_wire(
    id: &str,
    role: &str,
    units: &str,
    population: &str,
    functional: &str,
    regime: &str,
) -> ScientificQuantityWire {
    ScientificQuantityWire {
        version: 1,
        variable_id: id.to_owned(),
        variable_name: id.to_owned(),
        role: role.to_owned(),
        units: units.to_owned(),
        population_id: population.to_owned(),
        regime_id: regime.to_owned(),
        horizon: 0,
        functional_id: functional.to_owned(),
        conditioning: Vec::new(),
        transform_id: "identity".to_owned(),
    }
}

fn fit_quantities(
    parsed: &NativeFitJson,
) -> Result<(ScientificQuantityWire, Vec<ScientificQuantityWire>), String> {
    use antecedent::analysis::cohort_decision::{CATE_FUNCTIONAL_ID, ContrastDeclaration};
    if parsed.feature_names.len() != parsed.features.len()
        || parsed.feature_units.len() != parsed.features.len()
    {
        return Err("feature names, units and columns differ in count".to_owned());
    }
    let regime =
        ContrastDeclaration::regime_of(&parsed.treatment_name, parsed.active, parsed.control);
    let response = quantity_wire(
        &parsed.outcome_name,
        "outcome",
        &parsed.outcome_units,
        &parsed.population_id,
        CATE_FUNCTIONAL_ID,
        &regime,
    );
    let quantities: Vec<ScientificQuantityWire> = parsed
        .feature_names
        .iter()
        .zip(&parsed.feature_units)
        .map(|(name, units)| {
            quantity_wire(name, "covariate", units, &parsed.population_id, "mean", "observed")
        })
        .collect();
    Ok((response, quantities))
}

fn native_fit_of(
    parsed: &NativeFitJson,
) -> Result<antecedent::analysis::cohort_decision::NativeCohortFit, String> {
    use antecedent::analysis::cohort_decision::fit_cohort_effect;
    let (response, quantities) = fit_quantities(parsed)?;
    let columns: Vec<&[f64]> = parsed.features.iter().map(Vec::as_slice).collect();
    fit_cohort_effect(&parsed.outcome, &parsed.treatment, &columns, &response, &quantities)
        .map_err(|e| e.to_string())
}

fn native_fit_refusal(message: &str) -> String {
    RefusalJson::new(
        antecedent::reason::reason_code!("invalid_argument"),
        "bind",
        antecedent::reason::reason_details::cohort_decision::NATIVE_FIT_REFUSED,
        message,
    )
    .json()
}

fn fit_error_refusal(error: &antecedent::estimate::EstimationError) -> String {
    use antecedent::estimate::EstimationError;
    use antecedent::execution::AdmissionRefusal;
    if let EstimationError::Admission(admission) = error {
        let refusal = AdmissionRefusal::from(*admission);
        let code = if refusal.is_cancelled() {
            antecedent::reason::reason_code!("cancelled_no_claim")
        } else {
            antecedent::reason::reason_code!("execution_resource_limit")
        };
        return RefusalJson::new(
            code,
            "bind",
            antecedent::reason::reason_details::cohort_decision::NATIVE_FIT_REFUSED,
            &error.to_string(),
        )
        .json();
    }
    native_fit_refusal(&error.to_string())
}

fn native_fit_payload(
    native: &antecedent::analysis::cohort_decision::NativeCohortFit,
) -> PyResult<(String, Vec<u8>)> {
    let fit = native.linear_fit();
    let export = native.export();
    let bytes = export
        .to_bytes("cohort_decision_model")
        .map_err(|e| invalid_argument(format!("cohort_decision.fitted_model_invalid: {e}")))?;
    // The fit's export is a compact export: the container retains the export's own identity.
    let bytes = crate::bridge::family_output(
        COMPACT_MODEL_KIND,
        &serde_json::json!(export.identity()),
        &bytes,
    )?;
    let summary = serde_json::json!({
        "identity": export.identity(),
        "rows": fit.rows,
        "width": fit.width,
        "coefficients": fit.coefficients,
        "covariance": fit.covariance,
        "feature_names": native.rows().feature_ids,
    });
    Ok((summary.to_string(), bytes))
}

#[path = "cohort_decision_api/native_fit.rs"]
mod native_fit;

/// Fit a linear conditional effect natively (OLS on the declared basis and its treatment
/// interaction, HC3 covariance): `(summary json, export bytes, refusal json)`.
///
/// The seed stays `0`, the seed the direct fit used. Threads, cancellation and the memory
/// limit are the caller's.
#[pyfunction]
#[pyo3(signature = (fit_json, *, threads=None, cancel=None, memory_bytes=None))]
fn fit_native_cohort_effect(
    py: Python<'_>,
    fit_json: &str,
    threads: Option<u32>,
    cancel: Option<crate::PyCancellationToken>,
    memory_bytes: Option<crate::bridge::Limit<u64>>,
) -> PyResult<BuildPayload> {
    let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
    check_size(fit_json, "native fit")?;
    let parsed: NativeFitJson =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(fit_json)?)
            .map_err(|e| invalid_argument(format!("cohort_decision.invalid_request: {e}")))?;
    let ctx = crate::chain_decision_api::context(0, threads, cancel, memory_bytes);
    detach_catch(py, move || {
        let (response, quantities) = match fit_quantities(&parsed) {
            Ok(quantities) => quantities,
            Err(message) => return Ok((None, None, Some(native_fit_refusal(&message)))),
        };
        let columns: Vec<&[f64]> = parsed.features.iter().map(Vec::as_slice).collect();
        let plan = match antecedent::Study::compile_native_cohort_fit(
            &parsed.outcome,
            &parsed.treatment,
            &columns,
            &response,
            &quantities,
        ) {
            Ok(plan) => plan,
            Err(error) => return Ok((None, None, Some(fit_error_refusal(&error)))),
        };
        match plan.execute(&ctx) {
            Ok(run) => {
                let (summary, bytes) = native_fit_payload(&run.fit)?;
                Ok((Some(summary), Some(bytes), None))
            }
            Err(error) => Ok((None, None, Some(fit_error_refusal(&error)))),
        }
    })
}

/// The interval of a cohort source: the measured result for a source built from a native
/// fit whose rows are retained, a typed refusal otherwise:
/// `(measured inference, refusal json)`.
#[pyfunction]
#[pyo3(signature = (artifact, expectation_json, fit_json, level))]
#[allow(deprecated, reason = "the deprecated direct interval stays reachable until 4.0")]
fn cohort_decision_interval(
    py: Python<'_>,
    artifact: &[u8],
    expectation_json: &str,
    fit_json: Option<String>,
    level: f64,
) -> PyResult<(Option<crate::measured_inference_api::NativeMeasuredInference>, Option<String>)> {
    check_size(expectation_json, "cohort expectation")?;
    let parsed: ExpectationJson =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(expectation_json)?)
            .map_err(|e| invalid_argument(format!("cohort_decision.invalid_request: {e}")))?;
    let fit: Option<NativeFitJson> =
        match &fit_json {
            Some(text) => {
                check_size(text, "native fit")?;
                Some(crate::bridge::from_str_bounded(crate::bridge::admit_text(text)?).map_err(
                    |e| invalid_argument(format!("cohort_decision.invalid_request: {e}")),
                )?)
            }
            None => None,
        };
    let expectation = CohortExpectation {
        identity: parsed.identity,
        parent_claim: parsed.parent_claim,
        population_id: parsed.population_id,
        outcome_units: parsed.outcome_units,
        contrast_regime: parsed.contrast_regime,
        cohort_digest: parsed.cohort_digest,
    };
    let ctx = crate::execution_api::context(0);
    let artifact = match crate::bridge::family_input_io(artifact, SOURCE_KIND) {
        Ok(artifact) => artifact,
        Err(error) => {
            return Ok((
                None,
                Some(crate::transported_response_api::cohort_container_refusal_json(&error)),
            ));
        }
    };
    let artifact = artifact.as_slice();
    detach_catch(py, move || {
        let source = match CohortDecisionSource::consume_in(artifact, &expectation, &ctx) {
            Ok(source) => source,
            Err(error) => return Ok((None, Some(refusal_json(&error, "consume")))),
        };
        let Some(fit) = fit else {
            return Ok((None, Some(refusal_json(&source.interval_refusal(), "evaluate"))));
        };
        let native = match native_fit_of(&fit) {
            Ok(native) => native,
            Err(message) => return Ok((None, Some(native_fit_refusal(&message)))),
        };
        match antecedent::analysis::cohort_decision::measured_cohort_interval(
            &native, &source, level, &ctx,
        ) {
            Ok(measured) => Ok((
                Some(crate::measured_inference_api::NativeMeasuredInference::from_io(measured)?),
                None,
            )),
            Err(antecedent::io::IoError::Refused { code, message }) => {
                Ok((None, Some(RefusalJson::from_coded_message(code, "evaluate", &message).json())))
            }
            Err(other) => Err(crate::transport_common::error(other)),
        }
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    native_fit::register(m)?;
    m.add_function(wrap_pyfunction!(fit_native_cohort_effect, m)?)?;
    m.add_function(wrap_pyfunction!(cohort_decision_interval, m)?)?;
    m.add_function(wrap_pyfunction!(compiled::cohort_decision_compiled_interval, m)?)?;
    m.add_function(wrap_pyfunction!(build_cohort_decision_source, m)?)?;
    m.add_function(wrap_pyfunction!(consume_cohort_decision_source, m)?)?;
    m.add_function(wrap_pyfunction!(validate_cohort_binding, m)?)?;
    m.add_function(wrap_pyfunction!(normalize_cohort_weights, m)?)?;
    m.add_function(wrap_pyfunction!(cohort_decision_law_refusal, m)?)?;
    m.add_function(wrap_pyfunction!(cohort_decision_forward_claim, m)?)?;
    m.add_function(wrap_pyfunction!(cohort_decision_evaluate, m)?)?;
    m.add_function(wrap_pyfunction!(transport_cohort_effect, m)?)?;
    m.add_function(wrap_pyfunction!(transported::transport_cohort_effect_compiled, m)?)?;
    m.add_function(wrap_pyfunction!(transport_cohort_effect_verify, m)?)?;
    m.add_function(wrap_pyfunction!(transport_cohort_composition_node, m)?)?;
    m.add_function(wrap_pyfunction!(transported_cohort_refusal, m)?)
}
