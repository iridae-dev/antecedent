//! Bounded Python bridge for decision contracts.
//!
//! Python builds the contract declaration; the identity, validation, evaluation,
//! artifacts and refusals are Rust's. A refusal comes back as structured JSON
//! for the Python layer to raise as its own exception type.

use crate::bridge::{check_declared_size, external_refusal_json, serialization};
use antecedent::analysis::claim_decision_programs::{
    CompiledContractDecision, CompiledIdentifiedSetDecision, CompiledSuppliedClaimDecision,
    ContractSource, IdentifiedAction, IdentifiedSetCarrier, SuppliedClaimSet, TerminalError,
    compile_contract_decision, compile_identified_set_decision, compile_supplied_claim_decision,
};
use antecedent::analysis::inverse_query::MeanSource;
use antecedent::analysis::native_claims::NativeDecisionSource;
use antecedent::analysis::preference_decision::DecisionOutcome;
use antecedent::contract::ExternalRefusal;
use antecedent::design::decision_adapters::{
    AdaptedClaims, AdaptedDecision, IdentifiedSetDecision, IdentifiedUtility, IdentifiedVerdict,
};
use antecedent::design::decision_artifact::{
    DecisionContractArtifact, DecisionResultArtifact, contract_from_json_refusal_within,
    contract_from_json_within, contract_to_json, mean_result_to_json, result_to_json,
    source_digest,
};
use antecedent::design::decision_contract::AdmissibleDecisionContract;
use antecedent::design::decision_contract::{SourceRepresentation, SourceRequirement};
use antecedent::design::decision_eval::{DecisionEvalError, DecisionResult, MeanEstimate};
use antecedent::design::decision_robust_artifact::{
    AdmissibleContractArtifact, ExternalCallbackReceipt, ExternalTrustLimit, RobustResultArtifact,
    admissible_contract_from_json_refusal_within, admissible_contract_from_json_within,
    admissible_contract_to_json, atom_digests_of,
};
use antecedent::design::decision_robustness::AtomSupport;
use antecedent::design::decision_structural::{
    AtomStatus, StructuralDecisionResult, StructuralVerdict,
};
use antecedent::design::decision_wire::structural_name;
use antecedent::io::IoError;
use antecedent::io::quantity_wire::ScientificQuantityWire;
use antecedent::prelude::ExecutionContext;
use antecedent::scientific::ScientificQuantity;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use crate::decision_claims::{SupportWire, invalid_json, supplied_claims, support_from};
use crate::distribution_api::PyJointDistributionArtifact;

/// The `kind` of the Python `ExportedArtifact` that `AdmissibleContract.export` creates.
const CONTRACT_KIND: &str = "admissible_decision_contract_v1";
/// The `kind` of the Python `ExportedArtifact` that `RobustDecision.export` creates.
const ROBUST_KIND: &str = "robust_decision_result_v1";
/// The `kind` of the Python `ExportedArtifact` that `Contract.export` creates.
const ORDINARY_CONTRACT_KIND: &str = "decision_contract_v1";
/// The `kind` of the Python `ExportedArtifact` that `Decision.export` creates.
const RESULT_KIND: &str = "decision_result_v1";

fn check_size(json: &str) -> PyResult<()> {
    check_declared_size(json, "decision")
}

pub(crate) fn io_refusal(error: &IoError, stage: &'static str) -> String {
    let (code, detail, offending) = match error {
        IoError::Refused { code, message } => {
            (*code, message.split(':').next().unwrap_or("decision_artifact").to_owned(), None)
        }
        other => (
            antecedent::reason::reason_code!("decision_contract_unsatisfied"),
            antecedent::reason::reason_details::decision_contract::INVALID_DECLARATION.to_owned(),
            Some(other.to_string()),
        ),
    };
    external_refusal_json(&ExternalRefusal {
        code,
        stage,
        detail,
        offending,
        expected: None,
        supplied: None,
        capability: None,
        remedy: None,
    })
}

fn eval_refusal(error: &DecisionEvalError) -> String {
    external_refusal_json(&error.to_refusal())
}

/// The context a compiled decision program runs under: the caller's execution (work limits,
/// memory, cancellation, progress) applied on the calling thread.
fn decision_context() -> ExecutionContext {
    crate::execution_api::context(0)
}

/// Evaluate `contract` on `source` through its compiled program. The outer error is the
/// compiler's refusal, raised; the inner one is the evaluator's, returned as a refusal.
fn evaluate_compiled_contract(
    contract: antecedent::analysis::inverse_query::DecisionContract,
    source: ContractSource,
    evidence: Option<&antecedent::io::method_provenance::MethodProvenanceWire>,
) -> PyResult<Result<DecisionResult, DecisionEvalError>> {
    let ctx = decision_context();
    let program = compile_contract_decision(contract, source, &ctx).map_err(crate::py_err)?;
    match program.execute_with_evidence(&ctx, evidence) {
        Ok(result) => Ok(Ok(result)),
        Err(TerminalError::Kernel(error)) => Ok(Err(error)),
        Err(TerminalError::Refused(error)) => Err(crate::py_err(error)),
    }
}

/// A decision reply with the result's standing, statement and measurement added at the top
/// level.
pub(crate) fn with_outcome(json: &str, outcome: &DecisionResult) -> PyResult<String> {
    let mut value: serde_json::Value =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(json)?).map_err(serialization)?;
    value["standing"] = outcome.standing().as_str().into();
    value["statement"] = outcome.statement().into();
    value["measurement"] = crate::measurement_api::measurement_value(&outcome.measurement());
    Ok(value.to_string())
}

/// Validate a contract declaration; returns its normalized JSON (with the
/// recomputed identity) or a structured refusal.
#[pyfunction]
fn decision_contract_normalize(contract_json: &str) -> PyResult<(Option<String>, Option<String>)> {
    crate::catch_ffi(|| {
        check_size(contract_json)?;
        match contract_from_json_refusal_within(
            contract_json,
            &crate::transport_common::execution_context(0, None, None),
        ) {
            Ok(contract) => Ok((Some(contract_to_json(&contract).map_err(serialization)?), None)),
            Err(refusal) => Ok((None, Some(external_refusal_json(&refusal)))),
        }
    })
}

/// Evaluate a contract on aligned joint draws; returns the result JSON or a refusal.
#[pyfunction]
fn evaluate_decision(
    contract_json: &str,
    source: &PyJointDistributionArtifact,
) -> PyResult<(Option<String>, Option<String>)> {
    crate::catch_ffi(|| {
        check_size(contract_json)?;
        let contract = match contract_from_json_refusal_within(
            contract_json,
            &crate::transport_common::execution_context(0, None, None),
        ) {
            Ok(contract) => contract,
            Err(refusal) => return Ok((None, Some(external_refusal_json(&refusal)))),
        };
        match evaluate_compiled_contract(
            contract,
            ContractSource::Law(source.inner().clone()),
            None,
        )? {
            Ok(result) => {
                let json = result_to_json(&result, source.inner()).map_err(serialization)?;
                Ok((Some(with_outcome(&json, &result)?), None))
            }
            Err(error) => Ok((None, Some(eval_refusal(&error)))),
        }
    })
}

#[pyclass(frozen, module = "antecedent._native")]
struct PreparedContractDecision {
    program: CompiledContractDecision,
    declaration_len: usize,
    coordinates_len: Option<usize>,
    original_effect: Option<(Py<crate::AteAnalysisResult>, f64, String, String)>,
    original_response: Option<Py<crate::program_claims_api::PyNativeResponseClaim>>,
}

#[pyfunction]
fn prepare_decision_law(
    contract_json: &str,
    source: &PyJointDistributionArtifact,
) -> PyResult<(Option<PreparedContractDecision>, Option<String>)> {
    crate::catch_ffi(|| {
        check_size(contract_json)?;
        let contract = match contract_from_json_refusal_within(
            contract_json,
            &crate::transport_common::execution_context(0, None, None),
        ) {
            Ok(contract) => contract,
            Err(refusal) => return Ok((None, Some(external_refusal_json(&refusal)))),
        };
        let program = compile_contract_decision(
            contract,
            ContractSource::Law(source.inner().clone()),
            &decision_context(),
        )
        .map_err(crate::py_err)?;
        Ok((
            Some(PreparedContractDecision {
                program,
                declaration_len: contract_json.len(),
                coordinates_len: None,
                original_effect: None,
                original_response: None,
            }),
            None,
        ))
    })
}

#[pyfunction]
#[pyo3(signature = (contract_json, coordinates_json, means, provider_id, snapshot_id, causal_contract_id, original_effect=None, original_response=None))]
fn prepare_decision_means(
    contract_json: &str,
    coordinates_json: &str,
    means: Vec<f64>,
    provider_id: &str,
    snapshot_id: &str,
    causal_contract_id: &str,
    original_effect: Option<(Py<crate::AteAnalysisResult>, f64, String, String)>,
    original_response: Option<Py<crate::program_claims_api::PyNativeResponseClaim>>,
) -> PyResult<(Option<PreparedContractDecision>, Option<String>)> {
    crate::catch_ffi(|| {
        check_size(contract_json)?;
        check_size(coordinates_json)?;
        let contract = match contract_from_json_refusal_within(
            contract_json,
            &crate::transport_common::execution_context(0, None, None),
        ) {
            Ok(contract) => contract,
            Err(refusal) => return Ok((None, Some(external_refusal_json(&refusal)))),
        };
        let wires: Vec<ScientificQuantityWire> =
            crate::bridge::from_str_bounded(crate::bridge::admit_text(coordinates_json)?)
                .map_err(|e| crate::value_err(format!("invalid coordinates: {e}")))?;
        let coordinates = wires
            .into_iter()
            .map(|wire| {
                ScientificQuantity::try_from(wire).map_err(|e| crate::value_err(String::from(e)))
            })
            .collect::<PyResult<Vec<_>>>()?;
        let source = MeanSource {
            coordinates,
            means,
            provider_id: provider_id.to_owned(),
            snapshot_id: snapshot_id.to_owned(),
            causal_contract_id: causal_contract_id.to_owned(),
            rng_id: "none:mean_grid".to_owned(),
            estimate: MeanEstimate::Frequentist,
        };
        let program =
            compile_contract_decision(contract, ContractSource::Means(source), &decision_context())
                .map_err(crate::py_err)?;
        Ok((
            Some(PreparedContractDecision {
                program,
                declaration_len: contract_json.len(),
                coordinates_len: Some(coordinates_json.len()),
                original_effect,
                original_response,
            }),
            None,
        ))
    })
}

#[pymethods]
impl PreparedContractDecision {
    fn run(&self, py: Python<'_>) -> PyResult<DecisionPayload> {
        crate::catch_ffi(|| {
            check_decision_len(self.declaration_len)?;
            if let Some(size) = self.coordinates_len {
                check_decision_len(size)?;
            }
            let source = match self.program.source() {
                ContractSource::Law(law) => {
                    let result = match self.program.execute(&decision_context()) {
                        Ok(result) => result,
                        Err(TerminalError::Kernel(error)) => {
                            return Ok((None, Some(eval_refusal(&error))));
                        }
                        Err(TerminalError::Refused(error)) => return Err(crate::py_err(error)),
                    };
                    let json = result_to_json(&result, law).map_err(serialization)?;
                    return Ok((Some(with_outcome(&json, &result)?), None));
                }
                ContractSource::Means(source) => source,
            };
            let evidence = if let Some((result, value, units, population)) = &self.original_effect {
                use antecedent::analysis::decision_result::DecisionProjectionError;

                let result = result.try_borrow(py)?;
                let projected = match result.project_effect(units, population, *value) {
                    Ok(projected) => projected,
                    Err(DecisionProjectionError::Refusal(refusal)) => {
                        return Ok((None, Some(external_refusal_json(&refusal))));
                    }
                    Err(DecisionProjectionError::Declaration(message)) => {
                        return Err(crate::value_err(message));
                    }
                    Err(DecisionProjectionError::Compiler(error)) => {
                        return Err(crate::py_err(error));
                    }
                };
                if &projected.source != source {
                    return Err(crate::value_err("mean source differs from its retained effect"));
                }
                Some(result.performance.method_provenance.clone())
            } else if let Some(response) = &self.original_response {
                let response = response.try_borrow(py)?;
                let requirement = SourceRequirement {
                    any_of: vec![SourceRepresentation::Mean],
                    sampled_needs_error_receipt: false,
                };
                let input = match response
                    .claim
                    .decision_source_in(&requirement, &crate::execution_api::context(0))
                {
                    Ok(input) => input,
                    Err(refusal) => return Ok((None, Some(external_refusal_json(&refusal)))),
                };
                let NativeDecisionSource::Mean(expected) = input.source else {
                    return Err(crate::value_err("native response supplied no mean"));
                };
                if expected.coordinates != source.coordinates
                    || expected.means != source.means
                    || expected.provider_id != source.provider_id
                    || expected.snapshot_id != source.snapshot_id
                    || expected.causal_contract_id != source.causal_contract_id
                {
                    return Err(crate::value_err("mean source differs from its retained response"));
                }
                Some(response.authority.result.method_records())
            } else {
                None
            };
            match self.program.execute_with_evidence(&decision_context(), evidence.as_ref()) {
                Ok(result) => {
                    let json = mean_result_to_json(&result, source).map_err(serialization)?;
                    Ok((Some(with_outcome(&json, &result)?), None))
                }
                Err(TerminalError::Kernel(error)) => Ok((None, Some(eval_refusal(&error)))),
                Err(TerminalError::Refused(error)) => Err(crate::py_err(error)),
            }
        })
    }
}

/// Evaluate a contract on a mean-only source (one mean per coordinate, such as an
/// external response grid); returns the result JSON or a refusal. The result's
/// `lineage` is empty: the caller supplies the derivation of the means.
#[pyfunction]
#[pyo3(signature = (contract_json, coordinates_json, means, provider_id, snapshot_id, causal_contract_id, original_effect=None, original_response=None))]
fn evaluate_decision_means(
    py: Python<'_>,
    contract_json: &str,
    coordinates_json: &str,
    means: Vec<f64>,
    provider_id: &str,
    snapshot_id: &str,
    causal_contract_id: &str,
    original_effect: Option<(Py<crate::AteAnalysisResult>, f64, String, String)>,
    original_response: Option<Py<crate::program_claims_api::PyNativeResponseClaim>>,
) -> PyResult<(Option<String>, Option<String>)> {
    crate::bridge::admit_text(contract_json)?;
    crate::bridge::admit_text(coordinates_json)?;
    match prepare_decision_means(
        contract_json,
        coordinates_json,
        means,
        provider_id,
        snapshot_id,
        causal_contract_id,
        original_effect,
        original_response,
    )? {
        (Some(program), _) => program.run(py),
        (None, refusal) => Ok((None, refusal)),
    }
}

/// Export a contract artifact.
#[pyfunction]
fn export_decision_contract<'py>(
    py: Python<'py>,
    contract_json: &str,
    artifact_id: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    crate::catch_ffi(|| {
        check_size(contract_json)?;
        let contract = contract_from_json_within(
            contract_json,
            &crate::transport_common::execution_context(0, None, None),
        )
        .map_err(serialization)?;
        let artifact = DecisionContractArtifact::new(contract).map_err(serialization)?;
        let bytes = artifact.to_bytes(artifact_id).map_err(serialization)?;
        let container = crate::bridge::family_output(
            ORDINARY_CONTRACT_KIND,
            &serde_json::json!(artifact.identity()),
            &bytes,
        )?;
        Ok(PyBytes::new(py, &container))
    })
}

/// Load a contract artifact under the consumer's retained identity.
#[pyfunction]
fn load_decision_contract(data: &[u8], expected_identity: &str) -> PyResult<String> {
    crate::catch_ffi(|| {
        let data = crate::bridge::family_input(data, ORDINARY_CONTRACT_KIND)?;
        let artifact = DecisionContractArtifact::from_bytes(&data, expected_identity)
            .map_err(serialization)?;
        contract_to_json(artifact.contract()).map_err(serialization)
    })
}

/// Evaluate a contract on a source and export the bound result artifact.
#[pyfunction]
fn export_decision_result<'py>(
    py: Python<'py>,
    contract_json: &str,
    source: &PyJointDistributionArtifact,
    artifact_id: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    crate::catch_ffi(|| {
        check_size(contract_json)?;
        let contract = contract_from_json_within(
            contract_json,
            &crate::transport_common::execution_context(0, None, None),
        )
        .map_err(serialization)?;
        let result = evaluate_compiled_contract(
            contract,
            ContractSource::Law(source.inner().clone()),
            None,
        )?
        .map_err(serialization_eval)?;
        let identity = serde_json::json!(result.contract_identity);
        let artifact = DecisionResultArtifact::new(result, source.inner());
        let bytes = artifact.to_bytes(artifact_id).map_err(serialization)?;
        let container = crate::bridge::family_output(RESULT_KIND, &identity, &bytes)?;
        Ok(PyBytes::new(py, &container))
    })
}

fn serialization_eval(error: DecisionEvalError) -> PyErr {
    serialization(format!("{error:?}"))
}

/// Replay a stored result: load it under this contract and source, recompute,
/// and require an exact match. Returns the result JSON, or a refusal.
#[pyfunction]
fn replay_decision_result(
    data: &[u8],
    contract_json: &str,
    source: &PyJointDistributionArtifact,
) -> PyResult<(Option<String>, Option<String>)> {
    crate::catch_ffi(|| {
        check_size(contract_json)?;
        let contract = match contract_from_json_refusal_within(
            contract_json,
            &crate::transport_common::execution_context(0, None, None),
        ) {
            Ok(contract) => contract,
            Err(refusal) => return Ok((None, Some(external_refusal_json(&refusal)))),
        };
        let identity = contract.identity().map_err(|e| serialization(format!("{e:?}")))?;
        let data = match crate::bridge::family_input_io(data, RESULT_KIND) {
            Ok(family) => family,
            Err(error) => return Ok((None, Some(io_refusal(&error, "replay")))),
        };
        let outcome =
            DecisionResultArtifact::from_bytes(&data, &identity, &source_digest(source.inner()))
                .and_then(|artifact| artifact.replay(&contract, source.inner()).map(|()| artifact));
        match outcome {
            Ok(artifact) => {
                let json =
                    result_to_json(artifact.result(), source.inner()).map_err(serialization)?;
                Ok((Some(with_outcome(&json, artifact.result())?), None))
            }
            Err(error) => Ok((None, Some(io_refusal(&error, "replay")))),
        }
    })
}

/// Validate a derivation chain given as `[id, stage, [parent ids]]` rows and
/// return every link with its Merkle digest and its parents' digests, as JSON.
///
/// Python cannot hash, so a chain it extends (a decision over an external claim)
/// gets its digests here.
#[pyfunction]
fn composition_lineage(links_json: &str) -> PyResult<String> {
    crate::catch_ffi(|| {
        check_size(links_json)?;
        let rows: Vec<(String, String, Vec<String>)> =
            crate::bridge::from_str_bounded(crate::bridge::admit_text(links_json)?)
                .map_err(serialization)?;
        let parents: Vec<Vec<&str>> = rows
            .iter()
            .map(|(_, _, parents)| parents.iter().map(String::as_str).collect())
            .collect();
        let borrowed: Vec<(&str, &str, &[&str])> = rows
            .iter()
            .zip(&parents)
            .map(|((id, stage, _), parents)| (id.as_str(), stage.as_str(), parents.as_slice()))
            .collect();
        let wire = antecedent::io::external_claim_artifact::lineage_wire(&borrowed)
            .map_err(serialization)?;
        serde_json::to_string(&wire).map_err(serialization)
    })
}

/// BLAKE3 digest of a source's aligned draws, for retaining alongside a result.
#[pyfunction]
fn decision_source_digest(source: &PyJointDistributionArtifact) -> String {
    source_digest(source.inner())
}

// ---------------------------------------------------------------------------
// Admissible contracts, robustness, adapters and identified sets.
// ---------------------------------------------------------------------------

/// Refusal JSON for a malformed bridge argument that never reached Rust validation.
/// Validate an admissible declaration `{"contract": ..., "rules": ...}`; returns its
/// normalized JSON (with the recomputed identity) or a structured refusal.
#[pyfunction]
fn admissible_contract_normalize(
    declaration_json: &str,
) -> PyResult<(Option<String>, Option<String>)> {
    crate::catch_ffi(|| {
        check_size(declaration_json)?;
        match admissible_contract_from_json_refusal_within(
            declaration_json,
            &crate::transport_common::execution_context(0, None, None),
        ) {
            Ok(contract) => {
                Ok((Some(admissible_contract_to_json(&contract).map_err(serialization)?), None))
            }
            Err(refusal) => Ok((None, Some(external_refusal_json(&refusal)))),
        }
    })
}

/// Export an admissible contract artifact (base contract plus every rule).
#[pyfunction]
fn export_admissible_contract<'py>(
    py: Python<'py>,
    declaration_json: &str,
    artifact_id: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    crate::catch_ffi(|| {
        check_size(declaration_json)?;
        let contract = admissible_contract_from_json_within(
            declaration_json,
            &crate::transport_common::execution_context(0, None, None),
        )
        .map_err(serialization)?;
        let artifact = AdmissibleContractArtifact::new(contract).map_err(serialization)?;
        let bytes = artifact.to_bytes(artifact_id).map_err(serialization)?;
        let container = crate::bridge::family_output(
            CONTRACT_KIND,
            &serde_json::json!(artifact.identity()),
            &bytes,
        )?;
        Ok(PyBytes::new(py, &container))
    })
}

/// Load an admissible contract artifact under the consumer's retained identity.
#[pyfunction]
fn load_admissible_contract(data: &[u8], expected_identity: &str) -> PyResult<String> {
    crate::catch_ffi(|| {
        let data = crate::bridge::family_input(data, CONTRACT_KIND)?;
        let artifact = AdmissibleContractArtifact::from_bytes(&data, expected_identity)
            .map_err(serialization)?;
        admissible_contract_to_json(artifact.contract()).map_err(serialization)
    })
}

struct Prepared {
    contract: AdmissibleDecisionContract,
    adapted: AdaptedClaims,
    method_provenance: Option<antecedent::io::method_provenance::MethodProvenanceWire>,
}

/// Adapt claims for joint-scenario binding and identity-checked artifact replay.
fn prepare_claims(
    declaration_json: &str,
    kind: &str,
    claims_json: &str,
    sources: &[Option<PyRef<'_, PyJointDistributionArtifact>>],
) -> Result<Prepared, String> {
    let (contract, claims) = parse_claims(declaration_json, kind, claims_json, sources)?;
    let adapted = claims
        .adapt(contract.contract.structural_policy)
        .map_err(|e| external_refusal_json(&e.to_refusal()))?;
    Ok(Prepared { contract, adapted, method_provenance: None })
}

/// Parse the declaration and claims, then adapt and decide over them through the compiled
/// supplied-claim program. The outer error is the compiler's refusal, raised; the inner one
/// is a refusal JSON from adaptation or evaluation.
fn decide_compiled(
    declaration_json: &str,
    kind: &str,
    claims_json: &str,
    sources: &[Option<PyRef<'_, PyJointDistributionArtifact>>],
) -> PyResult<Result<(Prepared, AdaptedDecision), String>> {
    let (contract, claims) = match parse_claims(declaration_json, kind, claims_json, sources) {
        Ok(parsed) => parsed,
        Err(refusal) => return Ok(Err(refusal)),
    };
    let ctx = decision_context();
    let program = compile_supplied_claim_decision(contract, claims, &ctx).map_err(crate::py_err)?;
    execute_claims(&program, &ctx)
}

fn execute_claims(
    program: &CompiledSuppliedClaimDecision,
    ctx: &ExecutionContext,
) -> PyResult<Result<(Prepared, AdaptedDecision), String>> {
    match program.execute(ctx) {
        Ok(readout) => Ok(Ok((
            Prepared {
                contract: program.contract().clone(),
                adapted: readout.adapted,
                method_provenance: Some(readout.method_provenance),
            },
            readout.decision,
        ))),
        Err(TerminalError::Kernel(error)) => Ok(Err(external_refusal_json(&error.to_refusal()))),
        Err(TerminalError::Refused(error)) => Err(crate::py_err(error)),
    }
}

/// Parse the declaration and the claims of `kind`. The error is a refusal JSON.
fn parse_claims(
    declaration_json: &str,
    kind: &str,
    claims_json: &str,
    sources: &[Option<PyRef<'_, PyJointDistributionArtifact>>],
) -> Result<(AdmissibleDecisionContract, SuppliedClaimSet), String> {
    let contract = admissible_contract_from_json_refusal_within(
        declaration_json,
        &crate::transport_common::execution_context(0, None, None),
    )
    .map_err(|refusal| external_refusal_json(&refusal))?;
    Ok((contract, supplied_claims(kind, claims_json, sources, "claims")?))
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct TrustJson {
    kind: String,
    #[serde(default)]
    attestor: Option<String>,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ReceiptJson {
    atom_id: String,
    provider_id: String,
    snapshot_id: String,
    request_fingerprint: String,
    attested_value: f64,
    trust: TrustJson,
}

fn receipts_from(json: &str) -> Result<Vec<ExternalCallbackReceipt>, String> {
    let wires: Vec<ReceiptJson> = crate::bridge::from_str_bounded(json)
        .map_err(|e| invalid_json("decision_robust.invalid_receipts", Some(e.to_string())))?;
    wires
        .into_iter()
        .map(|w| {
            let trust = match (w.trust.kind.as_str(), w.trust.attestor) {
                ("externally_attested", Some(attestor)) => {
                    ExternalTrustLimit::ExternallyAttested { attestor }
                }
                ("verified_extension" | "verified_external", None) => {
                    ExternalTrustLimit::VerifiedExtension
                }
                (other, _) => {
                    return Err(invalid_json(
                        "decision_robust.external_trust_never_native",
                        Some(other.to_owned()),
                    ));
                }
            };
            Ok(ExternalCallbackReceipt {
                atom_id: w.atom_id,
                provider_id: w.provider_id,
                snapshot_id: w.snapshot_id,
                request_fingerprint: w.request_fingerprint,
                attested_value: w.attested_value,
                trust,
            })
        })
        .collect()
}

fn structural_verdict_json(verdict: &StructuralVerdict) -> serde_json::Value {
    use serde_json::json;
    match verdict {
        StructuralVerdict::InvariantBest(id) => json!({"kind": "invariant_best", "action": id}),
        StructuralVerdict::NoInvariantBest(leaders) => {
            json!({"kind": "no_invariant_best", "leaders": leaders})
        }
        StructuralVerdict::WorstCaseChoice(id) => {
            json!({"kind": "worst_case_choice", "action": id})
        }
        StructuralVerdict::Tied(actions) => json!({"kind": "tied", "actions": actions}),
        StructuralVerdict::BayesChoice { action, evaluated_mass } => {
            json!({"kind": "bayes_choice", "action": action, "evaluated_mass": evaluated_mass})
        }
        StructuralVerdict::ReportOnly => json!({"kind": "report_only"}),
        StructuralVerdict::InsufficientScience(why) => {
            json!({"kind": "insufficient_science", "reason": why})
        }
        StructuralVerdict::NoAdmissibleAction => json!({"kind": "no_admissible_action"}),
    }
}

pub(crate) fn structural_json(result: &StructuralDecisionResult) -> serde_json::Value {
    use serde_json::json;
    let atoms: Vec<serde_json::Value> = result
        .atoms
        .iter()
        .map(|atom| {
            let (status, reason, actions) = match &atom.status {
                AtomStatus::Evaluated(inner) => (
                    "evaluated",
                    None,
                    Some(
                        inner
                            .actions
                            .iter()
                            .map(|o| {
                                json!({"id": o.id, "admissible": o.admissible, "value": o.value})
                            })
                            .collect::<Vec<_>>(),
                    ),
                ),
                AtomStatus::Unidentified => ("unidentified", None, None),
                AtomStatus::Unevaluated(why) => ("unevaluated", Some(why.clone()), None),
            };
            json!({
                "id": atom.id,
                "probability": atom.probability,
                "status": status,
                "reason": reason,
                "actions": actions,
            })
        })
        .collect();
    let actions: Vec<serde_json::Value> = result
        .actions
        .iter()
        .map(|a| {
            json!({
                "id": a.id,
                "per_atom": a.per_atom,
                "range": a.range,
                "weighted_value": a.weighted_value,
                "mass_where_best": a.mass_where_best,
                "excluded_in": a.excluded_in,
            })
        })
        .collect();
    json!({
        "contract_identity": result.contract_identity,
        "policy": structural_name(result.policy),
        "atoms": atoms,
        "actions": actions,
        "unidentified_mass": result.unidentified_mass,
        "unevaluated_mass": result.unevaluated_mass,
        "evaluated_mass": result.evaluated_mass,
        "verdict": structural_verdict_json(&result.verdict),
    })
}

fn seal(
    prepared: &Prepared,
    decision: &AdaptedDecision,
    receipts_json: &str,
) -> Result<RobustResultArtifact, String> {
    let receipts = receipts_from(receipts_json)?;
    let artifact = RobustResultArtifact::new(
        &prepared.contract,
        decision.robust.clone(),
        &prepared.adapted.profile,
        &prepared.adapted.atoms,
        receipts,
    )
    .map_err(|e| io_refusal(&e, "seal"))?;
    Ok(match &prepared.method_provenance {
        Some(methods) => artifact.with_method_provenance(methods.clone()),
        None => artifact,
    })
}

fn robust_value(artifact: &RobustResultArtifact) -> Result<serde_json::Value, String> {
    let json = artifact.to_json().map_err(|e| io_refusal(&e, "seal"))?;
    crate::bridge::from_str_bounded(&json)
        .map_err(|e| invalid_json("decision_robust.json", Some(e.to_string())))
}

/// Evaluate claims under an admissible contract and report the structural result
/// and robustness verdict. `kind` is `point`, `graph_dependent`,
/// `weighted_graph_posterior` or `finite_scenarios`; `sources` aligns with the
/// claims (`None` for a claim without draws). Returns the result JSON or a refusal.
#[pyfunction]
fn evaluate_robust_decision(
    declaration_json: &str,
    kind: &str,
    claims_json: &str,
    sources: Vec<Option<PyRef<'_, PyJointDistributionArtifact>>>,
    receipts_json: &str,
) -> PyResult<(Option<String>, Option<String>)> {
    crate::bridge::admit_text(declaration_json)?;
    crate::bridge::admit_text(claims_json)?;
    crate::bridge::admit_text(receipts_json)?;
    crate::catch_ffi(|| {
        check_size(declaration_json)?;
        check_size(claims_json)?;
        check_size(receipts_json)?;
        Ok(robust_payload(
            decide_compiled(declaration_json, kind, claims_json, &sources)?,
            kind,
            receipts_json,
        ))
    })
}

type DecisionPayload = (Option<String>, Option<String>);

fn robust_payload(
    readout: Result<(Prepared, AdaptedDecision), String>,
    kind: &str,
    receipts_json: &str,
) -> DecisionPayload {
    let run = |(prepared, decision): (Prepared, AdaptedDecision)| -> Result<String, String> {
        let artifact = seal(&prepared, &decision, receipts_json)?;
        Ok(serde_json::json!({
            "kind": kind,
            "structural": structural_json(&decision.structural),
            "robust": robust_value(&artifact)?,
            "method_provenance": artifact.method_records(),
            "completion_counts": decision.completion_counts,
            "standing": decision.robust.standing().as_str(),
            "statement": decision.robust.statement(),
        })
        .to_string())
    };
    match readout.and_then(run) {
        Ok(json) => (Some(json), None),
        Err(refusal) => (None, Some(refusal)),
    }
}

#[pyclass(frozen, module = "antecedent._native")]
struct PreparedClaims {
    program: CompiledSuppliedClaimDecision,
    kind: String,
    receipts: String,
    declaration_len: usize,
    claims_len: usize,
}

#[pymethods]
impl PreparedClaims {
    fn run(&self) -> PyResult<DecisionPayload> {
        crate::catch_ffi(|| {
            check_decision_len(self.declaration_len)?;
            check_decision_len(self.claims_len)?;
            check_size(&self.receipts)?;
            Ok(robust_payload(
                execute_claims(&self.program, &decision_context())?,
                &self.kind,
                &self.receipts,
            ))
        })
    }
}

fn check_decision_len(len: usize) -> PyResult<()> {
    crate::bridge::check_declared_len(len, "decision declaration")
}

#[pyfunction]
fn prepare_claim_decision(
    declaration_json: &str,
    kind: &str,
    claims_json: &str,
    sources: Vec<Option<PyRef<'_, PyJointDistributionArtifact>>>,
    receipts_json: &str,
) -> PyResult<(Option<PreparedClaims>, Option<String>)> {
    crate::bridge::admit_text(declaration_json)?;
    crate::bridge::admit_text(claims_json)?;
    crate::bridge::admit_text(receipts_json)?;
    crate::catch_ffi(|| {
        check_size(declaration_json)?;
        check_size(claims_json)?;
        check_size(receipts_json)?;
        let (contract, claims) = match parse_claims(declaration_json, kind, claims_json, &sources) {
            Ok(parsed) => parsed,
            Err(refusal) => return Ok((None, Some(refusal))),
        };
        let program = compile_supplied_claim_decision(contract, claims, &decision_context())
            .map_err(crate::py_err)?;
        Ok((
            Some(PreparedClaims {
                program,
                kind: kind.to_owned(),
                receipts: receipts_json.to_owned(),
                declaration_len: declaration_json.len(),
                claims_len: claims_json.len(),
            }),
            None,
        ))
    })
}

/// Evaluate and export the robust result artifact. Returns the bytes or a refusal.
#[pyfunction]
fn export_robust_decision<'py>(
    py: Python<'py>,
    declaration_json: &str,
    kind: &str,
    claims_json: &str,
    sources: Vec<Option<PyRef<'_, PyJointDistributionArtifact>>>,
    receipts_json: &str,
    artifact_id: &str,
) -> PyResult<(Option<Bound<'py, PyBytes>>, Option<String>)> {
    crate::bridge::admit_text(declaration_json)?;
    crate::bridge::admit_text(claims_json)?;
    crate::bridge::admit_text(receipts_json)?;
    crate::catch_ffi(|| {
        check_size(declaration_json)?;
        check_size(claims_json)?;
        check_size(receipts_json)?;
        let exported = decide_compiled(declaration_json, kind, claims_json, &sources)?.and_then(
            |(prepared, decision)| {
                let artifact = seal(&prepared, &decision, receipts_json)?;
                let bytes = artifact.to_bytes(artifact_id).map_err(|e| io_refusal(&e, "export"))?;
                crate::bridge::family_output_io(
                    ROBUST_KIND,
                    &serde_json::json!(decision.robust.contract_identity),
                    &bytes,
                )
                .map_err(|e| io_refusal(&e, "export"))
            },
        );
        Ok(match exported {
            Ok(bytes) => (Some(PyBytes::new(py, &bytes)), None),
            Err(refusal) => (None, Some(refusal)),
        })
    })
}

/// Replay a stored robust result: load it under this contract and these claims,
/// recompute, and require an exact match. Returns `{robust, replay}` JSON or a
/// refusal. The replay says whether the result is natively verified.
#[pyfunction]
fn replay_robust_decision(
    data: &[u8],
    declaration_json: &str,
    kind: &str,
    claims_json: &str,
    sources: Vec<Option<PyRef<'_, PyJointDistributionArtifact>>>,
) -> PyResult<(Option<String>, Option<String>)> {
    crate::bridge::admit_text(declaration_json)?;
    crate::bridge::admit_text(claims_json)?;
    crate::catch_ffi(|| {
        check_size(declaration_json)?;
        check_size(claims_json)?;
        let run = || -> Result<String, String> {
            let prepared = prepare_claims(declaration_json, kind, claims_json, &sources)?;
            let identity =
                prepared.contract.identity().map_err(|e| external_refusal_json(&e.to_refusal()))?;
            let data = crate::bridge::family_input_io(data, ROBUST_KIND)
                .map_err(|e| io_refusal(&e, "replay"))?;
            let artifact = RobustResultArtifact::from_bytes(
                &data,
                &identity,
                &atom_digests_of(&prepared.adapted.atoms),
            )
            .map_err(|e| io_refusal(&e, "replay"))?;
            let receipt = artifact
                .replay(&prepared.contract, &prepared.adapted.atoms, &prepared.adapted.profile)
                .map_err(|e| io_refusal(&e, "replay"))?;
            Ok(serde_json::json!({
                "robust": robust_value(&artifact)?,
                "method_provenance": artifact.method_records(),
                "standing": artifact.result().standing().as_str(),
                "statement": artifact.result().statement(),
                "replay": {
                    "recomputed": receipt.recomputed,
                    "native_verified": receipt.native_verified,
                    "external_atoms": receipt.external_atoms,
                },
            })
            .to_string())
        };
        Ok(match run() {
            Ok(json) => (Some(json), None),
            Err(refusal) => (None, Some(refusal)),
        })
    })
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct UtilityWire {
    action_id: String,
    lower: f64,
    upper: f64,
    #[serde(default)]
    hard_exclusions: Vec<String>,
    #[serde(default)]
    support: Option<SupportWire>,
}

fn identified_verdict_json(verdict: &IdentifiedVerdict) -> serde_json::Value {
    use serde_json::json;
    match verdict {
        IdentifiedVerdict::NecessarilyBest(id) => {
            json!({"kind": "necessarily_best", "action": id})
        }
        IdentifiedVerdict::NoNecessarilyBest { possibly_optimal } => {
            json!({"kind": "no_necessarily_best", "actions": possibly_optimal})
        }
        IdentifiedVerdict::WorstCaseChoice(id) => {
            json!({"kind": "worst_case_choice", "action": id})
        }
        IdentifiedVerdict::MinimaxRegretChoice(id) => {
            json!({"kind": "minimax_regret_choice", "action": id})
        }
        IdentifiedVerdict::Tied(ids) => json!({"kind": "tied", "actions": ids}),
        IdentifiedVerdict::ReportOnly => json!({"kind": "report_only"}),
        IdentifiedVerdict::UnsupportedExtrapolation => json!({"kind": "unsupported_extrapolation"}),
        IdentifiedVerdict::InsufficientClaims(why) => {
            json!({"kind": "insufficient_claims", "reason": why})
        }
        IdentifiedVerdict::NoAdmissibleAction => json!({"kind": "no_admissible_action"}),
    }
}

fn identified_json(decision: &IdentifiedSetDecision) -> serde_json::Value {
    use serde_json::json;
    let actions: Vec<serde_json::Value> = decision
        .actions
        .iter()
        .map(|a| {
            let shortfalls: Vec<serde_json::Value> = a
                .support_shortfalls
                .iter()
                .map(|(input, status)| json!({"input": input, "status": status.as_str()}))
                .collect();
            json!({
                "id": a.id,
                "utility": [a.utility.0, a.utility.1],
                "hard_exclusions": a.hard_exclusions,
                "declared_exclusion": a.declared_exclusion,
                "support_shortfalls": shortfalls,
                "eligible": a.eligible,
                "dominated_by": a.dominated_by,
                "possibly_optimal": a.possibly_optimal,
                "necessarily_optimal": a.necessarily_optimal,
                "max_regret": a.max_regret,
            })
        })
        .collect();
    json!({
        "contract_identity": decision.contract_identity,
        "policy": structural_name(decision.policy),
        "actions": actions,
        "lower_leader": decision.lower_leader,
        "upper_leader": decision.upper_leader,
        "conflicting_leaders": decision.conflicting_leaders,
        "verdict": identified_verdict_json(&decision.verdict),
    })
}

/// Decide over per-action identified sets of utility (partial identification).
/// Returns the decision JSON or a refusal.
#[pyfunction]
fn evaluate_identified_set_decision(
    declaration_json: &str,
    utilities_json: &str,
) -> PyResult<DecisionPayload> {
    crate::bridge::admit_text(declaration_json)?;
    crate::bridge::admit_text(utilities_json)?;
    match prepare_identified_set_decision(declaration_json, utilities_json)? {
        (Some(plan), _) => plan.run(),
        (None, refusal) => Ok((None, refusal)),
    }
}

#[pyclass(frozen, module = "antecedent._native")]
struct PreparedIdentifiedSets {
    program: CompiledIdentifiedSetDecision,
    declaration_len: usize,
    utilities_len: usize,
}

#[pymethods]
impl PreparedIdentifiedSets {
    fn run(&self) -> PyResult<DecisionPayload> {
        crate::catch_ffi(|| {
            check_decision_len(self.declaration_len)?;
            check_decision_len(self.utilities_len)?;
            Ok(match self.program.execute(&decision_context()) {
                Ok(decision) => (Some(identified_json(&decision).to_string()), None),
                Err(TerminalError::Kernel(error)) => {
                    (None, Some(external_refusal_json(&error.to_refusal())))
                }
                Err(TerminalError::Refused(error)) => return Err(crate::py_err(error)),
            })
        })
    }
}

#[pyfunction]
fn prepare_identified_set_decision(
    declaration_json: &str,
    utilities_json: &str,
) -> PyResult<(Option<PreparedIdentifiedSets>, Option<String>)> {
    crate::catch_ffi(|| {
        check_size(declaration_json)?;
        check_size(utilities_json)?;
        let parse = || -> Result<(AdmissibleDecisionContract, Vec<IdentifiedUtility>), String> {
            let contract = admissible_contract_from_json_refusal_within(
                declaration_json,
                &crate::transport_common::execution_context(0, None, None),
            )
            .map_err(|refusal| external_refusal_json(&refusal))?;
            let wires: Vec<UtilityWire> =
                crate::bridge::from_str_bounded(utilities_json).map_err(|e| {
                    invalid_json(
                        antecedent::reason::reason_details::decision_adapters::INVALID_UTILITIES,
                        Some(e.to_string()),
                    )
                })?;
            let utilities = wires
                .into_iter()
                .map(|w| {
                    Ok(IdentifiedUtility {
                        action_id: w.action_id,
                        utility: antecedent::query::IdentifiedSet {
                            lower: w.lower,
                            upper: w.upper,
                        },
                        hard_exclusions: w.hard_exclusions,
                        support: support_from(w.support)?,
                    })
                })
                .collect::<Result<Vec<_>, String>>()?;
            Ok((contract, utilities))
        };
        let (contract, utilities) = match parse() {
            Ok(parsed) => parsed,
            Err(refusal) => return Ok((None, Some(refusal))),
        };
        let ctx = decision_context();
        let program = compile_identified_set_decision(
            contract,
            IdentifiedSetCarrier::from_utilities(utilities),
            &ctx,
        )
        .map_err(crate::py_err)?;
        Ok((
            Some(PreparedIdentifiedSets {
                program,
                declaration_len: declaration_json.len(),
                utilities_len: utilities_json.len(),
            }),
            None,
        ))
    })
}

/// An optional `(lower, upper)` interval paired with an optional refusal document.
type IntervalOrRefusal = (Option<(f64, f64)>, Option<String>);

/// Interval enclosure of an action's utility from one interval per input.
/// Returns `(lower, upper)` or a refusal.
#[pyfunction]
fn identified_utility_interval(
    declaration_json: &str,
    action_id: &str,
    intervals: Vec<(f64, f64)>,
) -> PyResult<IntervalOrRefusal> {
    crate::bridge::admit_text(declaration_json)?;
    match prepare_utility_interval(declaration_json, action_id, intervals)? {
        (Some(plan), _) => plan.run(),
        (None, refusal) => Ok((None, refusal)),
    }
}

#[pyfunction]
fn prepare_utility_interval(
    declaration_json: &str,
    action_id: &str,
    intervals: Vec<(f64, f64)>,
) -> PyResult<(Option<PreparedUtilityInterval>, Option<String>)> {
    crate::catch_ffi(|| {
        check_size(declaration_json)?;
        let contract = match admissible_contract_from_json_refusal_within(
            declaration_json,
            &crate::transport_common::execution_context(0, None, None),
        ) {
            Ok(contract) => contract,
            Err(refusal) => return Ok((None, Some(external_refusal_json(&refusal)))),
        };
        let inputs: Vec<antecedent::query::IdentifiedSet<f64>> = intervals
            .into_iter()
            .map(|(lower, upper)| antecedent::query::IdentifiedSet { lower, upper })
            .collect();
        let ctx = decision_context();
        let carrier = IdentifiedSetCarrier::new(vec![IdentifiedAction::Inputs {
            action_id: action_id.to_owned(),
            inputs,
            hard_exclusions: Vec::new(),
            support: AtomSupport::supported(),
        }]);
        let program =
            compile_identified_set_decision(contract, carrier, &ctx).map_err(crate::py_err)?;
        Ok((
            Some(PreparedUtilityInterval { program, declaration_len: declaration_json.len() }),
            None,
        ))
    })
}

#[pyclass(frozen, module = "antecedent._native")]
struct PreparedUtilityInterval {
    program: CompiledIdentifiedSetDecision,
    declaration_len: usize,
}

#[pymethods]
impl PreparedUtilityInterval {
    fn run(&self) -> PyResult<IntervalOrRefusal> {
        crate::catch_ffi(|| {
            check_decision_len(self.declaration_len)?;
            Ok(match self.program.utilities(&decision_context()) {
                Ok(utilities) => {
                    let set = &utilities[0].utility;
                    (Some((set.lower, set.upper)), None)
                }
                Err(TerminalError::Kernel(error)) => {
                    (None, Some(external_refusal_json(&error.to_refusal())))
                }
                Err(TerminalError::Refused(error)) => return Err(crate::py_err(error)),
            })
        })
    }
}
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    compiled_scenarios::register(m)?;
    m.add_class::<PreparedUtilityInterval>()?;
    m.add_function(wrap_pyfunction!(prepare_utility_interval, m)?)?;
    m.add_class::<PreparedContractDecision>()?;
    m.add_function(wrap_pyfunction!(prepare_decision_law, m)?)?;
    m.add_function(wrap_pyfunction!(prepare_decision_means, m)?)?;
    m.add_class::<PreparedClaims>()?;
    m.add_class::<PreparedIdentifiedSets>()?;
    m.add_function(wrap_pyfunction!(prepare_claim_decision, m)?)?;
    m.add_function(wrap_pyfunction!(prepare_identified_set_decision, m)?)?;
    m.add_function(wrap_pyfunction!(admissible_contract_normalize, m)?)?;
    m.add_function(wrap_pyfunction!(export_admissible_contract, m)?)?;
    m.add_function(wrap_pyfunction!(load_admissible_contract, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_robust_decision, m)?)?;
    m.add_function(wrap_pyfunction!(export_robust_decision, m)?)?;
    m.add_function(wrap_pyfunction!(replay_robust_decision, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_identified_set_decision, m)?)?;
    m.add_function(wrap_pyfunction!(identified_utility_interval, m)?)?;
    m.add_function(wrap_pyfunction!(decision_contract_normalize, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_decision, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_decision_means, m)?)?;
    m.add_function(wrap_pyfunction!(export_decision_contract, m)?)?;
    m.add_function(wrap_pyfunction!(load_decision_contract, m)?)?;
    m.add_function(wrap_pyfunction!(export_decision_result, m)?)?;
    m.add_function(wrap_pyfunction!(replay_decision_result, m)?)?;
    m.add_function(wrap_pyfunction!(composition_lineage, m)?)?;
    m.add_function(wrap_pyfunction!(decision_source_digest, m)?)
}

#[path = "decision_api/compiled_scenarios.rs"]
mod compiled_scenarios;
