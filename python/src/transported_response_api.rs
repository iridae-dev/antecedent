//! Python bridge for transported responses: a value carried to a target population with the
//! receipt that says how, the decision made on one, and the assumption range of its point.
//!
//! Python declares the value, the coordinates and the transport declaration; the receipt
//! checks, the admissibility rules, the decision, the assumption range and every refusal are
//! Rust's. A refusal comes back as structured JSON for the Python layer to raise as a typed
//! exception. A transported value is never native target data, and nothing here supplies a law,
//! an interval or a calibration claim for it.

use antecedent::analysis::cohort_decision::{CohortExpectation, consume_cohort_decision_source};
use antecedent::analysis::input_decision_programs::{
    CompiledBoundTransportedDecision, CompiledTransportedDecision, TerminalError,
    compile_bound_transported_decision, compile_transported_decision,
};
use antecedent::analysis::inverse_sources::{
    TransportDeclaration, TransportedResponse, TransportedRoute, TransportedValue,
};
use antecedent::analysis::transport_assumption_program::{
    CompiledTransportAssumptionRange, compile_transport_assumption_range,
};
use antecedent::analysis::transport_sensitivity::{
    TransportRoute, TransportSensitivityEntryRefusal, TransportSensitivityRequest, ViolationFamily,
    transport_sensitivity_spec,
};
use antecedent::analysis::{
    BoundDecisionContract, SupportPolicy, TransportedDemand, TransportedRefusal,
};
use antecedent::design::composition_boundary::UnsupportedActionPolicy;
use antecedent::design::decision_robust_artifact::admissible_contract_from_json_refusal_within;
use antecedent::design::transported_decision_artifact::export_transported_decision;
use antecedent::io::IoError;
use antecedent::io::quantity_wire::ScientificQuantityWire;
use antecedent::query::SupportStatus;
use antecedent::scientific::ScientificQuantity;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use serde::Deserialize;
use serde_json::{Value as Json, json};

use crate::bridge::{RefusalJson, check_declared_size, external_refusal_json};
use crate::distribution_api::PyJointDistributionArtifact;
use crate::prepared_api::PyPreparedAnalysis;
use crate::sensitivity_decision_api::PySensitivityArtifact;

type Refused<T> = (Option<T>, Option<String>);

fn check_size(text: &str, what: &str) -> PyResult<()> {
    check_declared_size(text, what)
}

/// A transported response a decision, an inverse query or a scene reads.
#[pyclass(name = "TransportedResponseHandle", skip_from_py_object)]
pub(crate) struct TransportedResponseHandle {
    pub(crate) inner: TransportedResponse,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DeclarationIn {
    route: TransportedRoute,
    source_identity: String,
    source_populations: Vec<String>,
    target_population: String,
    transport_identities: Vec<String>,
    assumptions: Vec<String>,
    support: String,
    #[serde(default)]
    uncalibrated_standard_error: Option<f64>,
    provider_id: String,
    snapshot_id: String,
    causal_contract_id: String,
}

fn declaration_of(text: &str) -> PyResult<TransportDeclaration> {
    check_size(text, "transport declaration")?;
    let wire: DeclarationIn = crate::bridge::from_str_bounded(crate::bridge::admit_text(text)?)
        .map_err(|e| crate::value_err(format!("invalid transport declaration: {e}")))?;
    let support = SupportStatus::from_name(&wire.support)
        .ok_or_else(|| crate::value_err(format!("unknown support status {:?}", wire.support)))?;
    Ok(TransportDeclaration {
        route: wire.route,
        source_identity: wire.source_identity,
        source_populations: wire.source_populations,
        target_population: wire.target_population,
        transport_identities: wire.transport_identities,
        assumptions: wire.assumptions,
        support,
        uncalibrated_standard_error: wire.uncalibrated_standard_error,
        provider_id: wire.provider_id,
        snapshot_id: wire.snapshot_id,
        causal_contract_id: wire.causal_contract_id,
    })
}

pub(crate) fn quantities_of(text: &str, what: &str) -> PyResult<Vec<ScientificQuantity>> {
    check_size(text, what)?;
    let wires: Vec<ScientificQuantityWire> =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(text)?)
            .map_err(|e| crate::value_err(format!("invalid {what}: {e}")))?;
    wires
        .into_iter()
        .map(|wire| ScientificQuantity::try_from(wire).map_err(crate::value_err))
        .collect()
}

pub(crate) fn quantity_of(text: &str, what: &str) -> PyResult<ScientificQuantity> {
    check_size(text, what)?;
    let wire: ScientificQuantityWire =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(text)?)
            .map_err(|e| crate::value_err(format!("invalid {what}: {e}")))?;
    ScientificQuantity::try_from(wire).map_err(crate::value_err)
}

fn value_json(response: &TransportedResponse) -> PyResult<Json> {
    let coordinates: Vec<Json> = response
        .coordinates()
        .iter()
        .map(|q| {
            serde_json::to_value(ScientificQuantityWire::from(q))
                .map_err(|error| crate::serialization_err(error.to_string()))
        })
        .collect::<PyResult<_>>()?;
    Ok(match response.value() {
        TransportedValue::Means(mean) => json!({
            "kind": "point",
            "coordinates": coordinates,
            "means": mean.means,
            "provider_id": mean.provider_id,
            "snapshot_id": mean.snapshot_id,
            "causal_contract_id": mean.causal_contract_id,
        }),
        TransportedValue::Law(_) => json!({"kind": "law", "coordinates": coordinates}),
    })
}

#[pymethods]
impl TransportedResponseHandle {
    /// The receipt (route, populations, transport identities, assumptions, support label,
    /// representation, uncalibrated standard error) as JSON.
    fn receipt_json(&self) -> PyResult<String> {
        serde_json::to_string(self.inner.receipt())
            .map_err(|error| crate::serialization_err(error.to_string()))
    }

    /// The value (coordinates and means for a point, coordinates for a law) as JSON.
    fn value_json(&self) -> PyResult<String> {
        Ok(value_json(&self.inner)?.to_string())
    }

    /// Canonical identity of the receipt.
    fn identity(&self) -> String {
        self.inner.receipt().canonical_identity()
    }
}

fn transported_refusal_json(refusal: &antecedent::analysis::TransportedRefusal) -> String {
    external_refusal_json(&refusal.to_refusal())
}

/// A transported point: one mean per coordinate.
#[pyfunction]
fn transported_response_declared_point(
    coordinates_json: &str,
    means: Vec<f64>,
    declaration_json: &str,
) -> PyResult<Refused<TransportedResponseHandle>> {
    crate::catch_ffi(|| {
        let coordinates = quantities_of(coordinates_json, "transported coordinates")?;
        let declaration = declaration_of(declaration_json)?;
        Ok(match TransportedResponse::declared_point(coordinates, means, &declaration) {
            Ok(inner) => (Some(TransportedResponseHandle { inner }), None),
            Err(refusal) => (None, Some(transported_refusal_json(&refusal))),
        })
    })
}

/// A transported law: aligned draws under a declared transport model.
#[pyfunction]
fn transported_response_declared_law(
    law: PyRef<'_, PyJointDistributionArtifact>,
    declaration_json: &str,
) -> PyResult<Refused<TransportedResponseHandle>> {
    crate::catch_ffi(|| {
        let declaration = declaration_of(declaration_json)?;
        Ok(match TransportedResponse::declared_law(law.inner().clone(), &declaration) {
            Ok(inner) => (Some(TransportedResponseHandle { inner }), None),
            Err(refusal) => (None, Some(transported_refusal_json(&refusal))),
        })
    })
}

/// The `kind` of the Python `ExportedArtifact` that `CohortDecisionSource.export` creates.
pub(crate) const COHORT_SOURCE_KIND: &str = "cohort_decision_source_v1";

/// The refusal of a container the binding could not open as a cohort-decision source.
pub(crate) fn cohort_container_refusal_json(error: &IoError) -> String {
    RefusalJson::new(
        error.reason_code().unwrap_or(antecedent::reason::reason_code!("invalid_argument")),
        "consume",
        antecedent::reason::reason_details::cohort_decision::CONTAINER_INVALID,
        &error.to_string(),
    )
    .remedy(Some("supply an artifact written by this library version"))
    .json()
}

/// The transported response of a cohort-decision source built under a declared covariate
/// shift, re-derived from the source's artifact bytes under the retained identity.
#[pyfunction]
fn transported_response_from_shifted_cohort(
    artifact: &[u8],
    expected_identity: &str,
) -> Refused<TransportedResponseHandle> {
    let expectation = CohortExpectation {
        identity: expected_identity.to_owned(),
        parent_claim: None,
        population_id: None,
        outcome_units: None,
        contrast_regime: None,
        cohort_digest: None,
    };
    let artifact = match crate::bridge::family_input_io(artifact, COHORT_SOURCE_KIND) {
        Ok(family) => family,
        Err(error) => return (None, Some(cohort_container_refusal_json(&error))),
    };
    let source = match consume_cohort_decision_source(&artifact, &expectation) {
        Ok(source) => source,
        Err(error) => {
            return (
                None,
                Some(
                    RefusalJson::new(error.code, "consume", error.detail, &error.to_string())
                        .offending(Some(&error.subject))
                        .remedy(Some(error.remedy))
                        .json(),
                ),
            );
        }
    };
    match TransportedResponse::from_shifted_cohort(&source) {
        Ok(inner) => (Some(TransportedResponseHandle { inner }), None),
        Err(refusal) => (None, Some(transported_refusal_json(&refusal))),
    }
}

fn parse_demand(name: &str) -> PyResult<TransportedDemand> {
    match name {
        "expected_utility" => Ok(TransportedDemand::ExpectedUtility),
        "law" => Ok(TransportedDemand::Law),
        "interval" => Ok(TransportedDemand::Interval),
        other => Err(crate::value_err(format!("unknown transported demand {other:?}"))),
    }
}

fn parse_unsupported(name: &str) -> PyResult<UnsupportedActionPolicy> {
    match name {
        "compare_supported" => Ok(UnsupportedActionPolicy::CompareSupported),
        "require_all" => Ok(UnsupportedActionPolicy::RequireAllActions),
        other => Err(crate::value_err(format!("unknown unsupported-action policy {other:?}"))),
    }
}

/// Decide an admissible contract on a transported response, bound to the identities of the
/// causal contract of a prepared analysis.
///
/// Returns the decision JSON (the support-aware decision, the receipt, the assumptions and the
/// bound identity) or a structured refusal.
#[pyfunction]
fn transported_decision_evaluate(
    prepared: PyRef<'_, PyPreparedAnalysis>,
    declaration_json: &str,
    response: PyRef<'_, TransportedResponseHandle>,
    demand: &str,
    unsupported: &str,
    weakest_support: &str,
) -> PyResult<Refused<String>> {
    match prepare_transported_decision(
        prepared,
        declaration_json,
        response,
        demand,
        unsupported,
        weakest_support,
    )? {
        (Some(bound), _) => bound.run(),
        (None, error) => Ok((None, error)),
    }
}

#[pyclass(frozen, module = "antecedent._native")]
struct PreparedTransportedDecision(CompiledBoundTransportedDecision);

#[pyfunction]
fn prepare_transported_decision(
    prepared: PyRef<'_, PyPreparedAnalysis>,
    declaration_json: &str,
    response: PyRef<'_, TransportedResponseHandle>,
    demand: &str,
    unsupported: &str,
    weakest_support: &str,
) -> PyResult<Refused<PreparedTransportedDecision>> {
    crate::catch_ffi(|| {
        check_size(declaration_json, "decision declaration")?;
        let demand = parse_demand(demand)?;
        let policy = support_policy_of(unsupported, weakest_support)?;
        let admissible = match admissible_contract_from_json_refusal_within(
            declaration_json,
            &crate::transport_common::execution_context(0, None, None),
        ) {
            Ok(contract) => contract,
            Err(refusal) => return Ok((None, Some(external_refusal_json(&refusal)))),
        };
        let causal = prepared.inner.inspect().map_err(crate::py_err)?;
        let bound = match BoundDecisionContract::bind(&causal, admissible) {
            Ok(bound) => bound,
            Err(refusal) => return Ok((None, Some(external_refusal_json(&refusal)))),
        };
        let ctx = crate::execution_api::context(0);
        let program =
            compile_bound_transported_decision(bound, response.inner.clone(), demand, policy, &ctx)
                .map_err(crate::py_err)?;
        Ok((Some(PreparedTransportedDecision(program)), None))
    })
}

#[pymethods]
impl PreparedTransportedDecision {
    fn run(&self) -> PyResult<Refused<String>> {
        crate::catch_ffi(|| {
            let ctx = crate::execution_api::context(0);
            let program = &self.0;
            Ok(match program.execute(&ctx) {
                Ok(decided) => {
                    let receipt = serde_json::to_value(decided.receipt())
                        .map_err(|error| crate::serialization_err(error.to_string()))?;
                    let inner = decided.decision();
                    let inspection = decided.inspect();
                    (
                        Some(
                            json!({
                                "decision": crate::composition_api::supported_json(&inner.decision),
                                "receipt": receipt,
                                "assumptions": inner.assumptions,
                                "inference": inner.inference,
                                "native_target_data": inspection.native_target_data,
                                "identity": decided.identity(),
                                "decision_identity": inner.identity,
                                "bound_identity": decided.bound_identity(),
                                "causal_target": decided.causal_target(),
                                "causal_identification": decided.causal_identification(),
                            })
                            .to_string(),
                        ),
                        None,
                    )
                }
                Err(TerminalError::Kernel(refusal)) => {
                    (None, Some(external_refusal_json(&refusal)))
                }
                Err(TerminalError::Refused(error)) => return Err(crate::py_err(error)),
            })
        })
    }
}

#[pyclass(frozen, module = "antecedent._native")]
struct PreparedTransportedPoint(CompiledTransportedDecision);

#[pyfunction]
fn prepare_transported_point(
    declaration_json: &str,
    response: PyRef<'_, TransportedResponseHandle>,
    demand: &str,
    unsupported: &str,
    weakest_support: &str,
) -> PyResult<Refused<PreparedTransportedPoint>> {
    crate::catch_ffi(|| {
        check_size(declaration_json, "decision declaration")?;
        let demand = parse_demand(demand)?;
        let policy = support_policy_of(unsupported, weakest_support)?;
        let ctx = crate::execution_api::context(0);
        let contract =
            match antecedent::design::decision_artifact::contract_from_json_refusal_within(
                declaration_json,
                &ctx,
            ) {
                Ok(c) => c,
                Err(e) => return Ok((None, Some(external_refusal_json(&e)))),
            };
        let program =
            compile_transported_decision(contract, response.inner.clone(), demand, policy, &ctx)
                .map_err(crate::py_err)?;
        Ok((Some(PreparedTransportedPoint(program)), None))
    })
}

#[pymethods]
impl PreparedTransportedPoint {
    fn run(&self) -> PyResult<Refused<String>> {
        crate::catch_ffi(|| {
            let ctx = crate::execution_api::context(0);
            Ok(match self.0.execute(&ctx) {
                Ok(inner) => {
                    let wire = json!({
                        "decision": crate::composition_api::supported_json(&inner.decision),
                        "receipt": inner.receipt,
                        "assumptions": inner.assumptions,
                        "inference": inner.inference,
                        "identity": inner.identity,
                    });
                    (Some(wire.to_string()), None)
                }
                Err(TerminalError::Kernel(error)) => (None, Some(transported_refusal_json(&error))),
                Err(TerminalError::Refused(error)) => return Err(crate::py_err(error)),
            })
        })
    }
}

const DECISION_ARTIFACT_STAGE: &str = "transported_decision";

fn decision_artifact_refusal(error: &IoError) -> String {
    match error {
        IoError::Refused { code, message } => {
            RefusalJson::from_coded_message(code, DECISION_ARTIFACT_STAGE, message).json()
        }
        other => RefusalJson::new(
            antecedent::reason::reason_code!("invalid_argument"),
            DECISION_ARTIFACT_STAGE,
            antecedent::reason::reason_details::transported_decision_artifact::INVALID,
            &other.to_string(),
        )
        .json(),
    }
}

pub(crate) fn support_policy_of(
    unsupported: &str,
    weakest_support: &str,
) -> PyResult<SupportPolicy> {
    Ok(SupportPolicy {
        unsupported: parse_unsupported(unsupported)?,
        weakest_support: SupportStatus::from_name(weakest_support).ok_or_else(|| {
            crate::value_err(format!("unknown support status {weakest_support:?}"))
        })?,
    })
}

/// Seal a decision made on a transported point: the contract, the carried point with its
/// receipt, the support policy that accepted it and the values the decision produced.
///
/// A transported law is refused (`route_not_supported`): it is exported as its distribution
/// artifact.
#[pyfunction]
fn transported_decision_export(
    py: Python<'_>,
    declaration_json: &str,
    response: PyRef<'_, TransportedResponseHandle>,
    unsupported: &str,
    weakest_support: &str,
    artifact_id: &str,
) -> PyResult<Refused<Py<PyBytes>>> {
    crate::catch_ffi(|| {
        check_size(declaration_json, "decision declaration")?;
        let policy = support_policy_of(unsupported, weakest_support)?;
        let admissible = match admissible_contract_from_json_refusal_within(
            declaration_json,
            &crate::transport_common::execution_context(0, None, None),
        ) {
            Ok(contract) => contract,
            Err(refusal) => return Ok((None, Some(external_refusal_json(&refusal)))),
        };
        Ok(
            match export_transported_decision(
                &admissible.contract,
                &response.inner,
                &policy,
                artifact_id,
            ) {
                Ok(bytes) => (Some(PyBytes::new(py, &bytes).unbind()), None),
                Err(error) => (None, Some(decision_artifact_refusal(&error))),
            },
        )
    })
}

/// Consume a transported decision artifact: rebuild the contract, validate the receipt,
/// re-evaluate the decision and require the stored identity and every action value to match bit
/// for bit. Returns the re-derived decision JSON and the carried response.
#[pyfunction]
#[pyo3(signature = (artifact, expected_identity=None, retained_identity=None, cancel=None))]
fn transported_decision_consume(
    artifact: &[u8],
    expected_identity: Option<&str>,
    retained_identity: Option<&str>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<(Option<String>, Option<TransportedResponseHandle>, Option<String>)> {
    let retained = crate::retained_artifact_api::retained(retained_identity)?;
    crate::catch_ffi(|| {
        let ctx = crate::transport_common::execution_context(0, None, cancel);
        let consumed = match &retained {
            Some(retained) => antecedent::design::transported_decision_artifact::consume_transported_decision_expecting_within(
                artifact,
                expected_identity,
                retained,
                &ctx,
            ),
            None => antecedent::design::transported_decision_artifact::consume_transported_decision_within(
                artifact,
                expected_identity,
                &ctx,
            ),
        };
        Ok(match consumed {
            Ok(consumed) => {
                let receipt = serde_json::to_value(&consumed.decision.receipt)
                    .map_err(|error| crate::serialization_err(error.to_string()))?;
                (
                    Some(
                        json!({
                            "decision": crate::composition_api::supported_json(
                                &consumed.decision.decision
                            ),
                            "receipt": receipt,
                            "assumptions": consumed.decision.assumptions,
                            "inference": consumed.decision.inference,
                            "decision_identity": consumed.decision.identity,
                        })
                        .to_string(),
                    ),
                    Some(TransportedResponseHandle { inner: consumed.response }),
                    None,
                )
            }
            Err(error) => (None, None, Some(decision_artifact_refusal(&error))),
        })
    })
}

fn entry_refusal_json(error: &TransportSensitivityEntryRefusal) -> String {
    RefusalJson::new(
        error.reason_code(),
        "transport_sensitivity",
        error.detail(),
        &error.to_string(),
    )
    .remedy(Some(error.remedy()))
    .json()
}

/// The assumption range of one coordinate of a transported point and the sealed sensitivity
/// artifact of the decision between acting on it and keeping a reference value.
///
/// Returns `(artifact, range json, refusal json)`.
#[pyfunction]
#[pyo3(signature = (response, family, bound, grid_points, reference_json, reference_value, *, coordinate=0, route=None))]
#[allow(clippy::too_many_arguments)] // Mirrors the Python signature.
fn transport_sensitivity_build(
    response: PyRef<'_, TransportedResponseHandle>,
    family: &str,
    bound: f64,
    grid_points: usize,
    reference_json: &str,
    reference_value: f64,
    coordinate: usize,
    route: Option<&str>,
) -> PyResult<(Option<PySensitivityArtifact>, Option<String>, Option<String>)> {
    match prepare_transport_range(
        response,
        family,
        bound,
        grid_points,
        reference_json,
        reference_value,
        coordinate,
        route,
    )? {
        (Some(range), _) => range.run(),
        (None, error) => Ok((None, None, error)),
    }
}

#[pyclass(frozen, module = "antecedent._native")]
struct PreparedTransportRange {
    program: CompiledTransportAssumptionRange,
    reference: ScientificQuantity,
    reference_value: f64,
}

#[pyfunction]
#[pyo3(signature = (response, family, bound, grid_points, reference_json, reference_value, *, coordinate=0, route=None))]
#[allow(clippy::too_many_arguments)] // Mirrors the Python signature.
fn prepare_transport_range(
    response: PyRef<'_, TransportedResponseHandle>,
    family: &str,
    bound: f64,
    grid_points: usize,
    reference_json: &str,
    reference_value: f64,
    coordinate: usize,
    route: Option<&str>,
) -> PyResult<Refused<PreparedTransportRange>> {
    crate::catch_ffi(|| {
        let family = match family {
            "additive_shift" => ViolationFamily::AdditiveShift { bound },
            "proportional_shift" => ViolationFamily::ProportionalShift { bound },
            other => return Err(crate::value_err(format!("unknown violation family {other:?}"))),
        };
        let route = match route {
            None => None,
            Some(name) => Some(
                TransportRoute::ALL
                    .into_iter()
                    .find(|candidate| candidate.as_str() == name)
                    .ok_or_else(|| crate::value_err(format!("unknown transport route {name:?}")))?,
            ),
        };
        let reference = quantity_of(reference_json, "reference quantity")?;
        let request = TransportSensitivityRequest { coordinate, route, family, grid_points };
        let spec = match transport_sensitivity_spec(&response.inner, &request) {
            Ok(spec) => spec,
            Err(error) => return Ok((None, Some(entry_refusal_json(&error)))),
        };
        // The kernel ignores the context. The native has no seed; this context only compiles
        // and passes the support gate.
        let ctx = crate::execution_api::context(0);
        let program = match compile_transport_assumption_range(spec, &ctx) {
            Ok(program) => program,
            Err(error) => return Err(crate::py_err(error)),
        };
        Ok((Some(PreparedTransportRange { program, reference, reference_value }), None))
    })
}

#[pymethods]
impl PreparedTransportRange {
    fn run(&self) -> PyResult<(Option<PySensitivityArtifact>, Option<String>, Option<String>)> {
        crate::catch_ffi(|| {
            let ctx = crate::execution_api::context(0);
            let program = &self.program;
            let reference_value = self.reference_value;
            let range = match program.execute(&ctx) {
                Ok(range) => range,
                Err(TerminalError::Kernel(error)) => {
                    return Ok((None, None, Some(entry_refusal_json(&error.into()))));
                }
                Err(TerminalError::Refused(error)) => return Err(crate::py_err(error)),
            };
            let artifact = match range.to_artifact(&self.reference, reference_value) {
                Ok(artifact) => artifact,
                Err(error) => {
                    return Ok((None, None, Some(entry_refusal_json(&error.into()))));
                }
            };
            let (low, high) = range.range_at_bound();
            let summary = json!({
                "route": range.route().as_str(),
                "premise": range.premise().as_str(),
                "family": range.family().scale(),
                "bound": range.family().bound(),
                "point_value": range.point_value(),
                "grid": range.grid(),
                "lower": range.lower(),
                "upper": range.upper(),
                "range_at_bound": [low, high],
                "reference_value": reference_value,
                "reference_reached_at": range.reference_reached_at(reference_value),
                "statement": range.statement(),
                "identity": range.identity().to_hex(),
            });
            Ok((
                Some(PySensitivityArtifact {
                    artifact,
                    source: std::sync::Mutex::new(None),
                    recipe: None,
                }),
                Some(summary.to_string()),
                None,
            ))
        })
    }
}

/// Project the prepared analysis's retained transport result onto a transported response.
///
/// A result that is not a transport, or a transport whose receipt fields are not
/// already on it, comes back as a refusal. The handle's identity is the receipt's.
#[pyfunction]
fn project_transported_response(
    prepared: PyRef<'_, PyPreparedAnalysis>,
) -> PyResult<Refused<TransportedResponseHandle>> {
    crate::catch_ffi(|| {
        let Some(result) = prepared.retained_result() else {
            return Ok((None, Some(transported_refusal_json(&TransportedRefusal::NotTransported))));
        };
        Ok(match antecedent::analysis::project_transported_response(result) {
            Ok(inner) => (Some(TransportedResponseHandle { inner }), None),
            Err(refusal) => (None, Some(transported_refusal_json(&refusal))),
        })
    })
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PreparedTransportedDecision>()?;
    module.add_class::<PreparedTransportedPoint>()?;
    module.add_class::<PreparedTransportRange>()?;
    module.add_function(wrap_pyfunction!(prepare_transported_point, module)?)?;
    module.add_function(wrap_pyfunction!(prepare_transported_decision, module)?)?;
    module.add_function(wrap_pyfunction!(prepare_transport_range, module)?)?;
    module.add_class::<TransportedResponseHandle>()?;
    module.add_function(wrap_pyfunction!(project_transported_response, module)?)?;
    module.add_function(wrap_pyfunction!(transported_response_declared_point, module)?)?;
    module.add_function(wrap_pyfunction!(transported_response_declared_law, module)?)?;
    module.add_function(wrap_pyfunction!(transported_response_from_shifted_cohort, module)?)?;
    module.add_function(wrap_pyfunction!(transported_decision_evaluate, module)?)?;
    module.add_function(wrap_pyfunction!(transported_decision_export, module)?)?;
    module.add_function(wrap_pyfunction!(transported_decision_consume, module)?)?;
    module.add_function(wrap_pyfunction!(transport_sensitivity_build, module)?)?;
    Ok(())
}
