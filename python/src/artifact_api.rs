//! Python bridge for standalone format-0.5 causal wire artifacts.

use crate::NumericColumn;
use crate::bridge::serialization as serialization_error;
use antecedent::io::{
    CausalPayloadWire, CausalQueryWire, CausalResponseWire, ExternalEstimateAttach,
    InterferenceEstimateWire, TransportEffectEstimateWire, TransportIdentificationWire,
    encode_causal_payload_artifact, encode_external_estimate_claim, executed_functional_labels,
    parse_digest_hex,
};
use numpy::PyArray1;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use serde::Serialize;
use serde::de::DeserializeOwned;

#[pyclass(skip_from_py_object)]
struct DecodedCausalArtifact {
    #[pyo3(get)]
    artifact_id: String,
    #[pyo3(get)]
    format_major: u16,
    #[pyo3(get)]
    format_minor: u16,
    #[pyo3(get)]
    payload_kind: String,
    #[pyo3(get)]
    variable_names: Vec<String>,
    #[pyo3(get)]
    payload_json: String,
    #[pyo3(get)]
    contract_json: Option<String>,
}

fn parse<T: DeserializeOwned>(json: &str) -> PyResult<T> {
    crate::bridge::from_str_bounded(crate::bridge::admit_text(json)?).map_err(serialization_error)
}

fn json<T: Serialize>(value: &T) -> PyResult<String> {
    serde_json::to_string(value).map_err(serialization_error)
}

fn parse_payload(kind: &str, payload_json: &str) -> PyResult<CausalPayloadWire> {
    Ok(match kind {
        "query" => {
            let wire = parse::<CausalQueryWire>(payload_json)?;
            let domain =
                antecedent::io::causal_query_from_wire(&wire).map_err(serialization_error)?;
            CausalPayloadWire::Query(Box::new(
                antecedent::io::causal_query_to_wire(&domain).map_err(serialization_error)?,
            ))
        }
        "static_result" => CausalPayloadWire::StaticResult(Box::new(parse::<
            antecedent::io::StaticResultWire,
        >(payload_json)?)),
        "response_result" => {
            let wire = parse::<CausalResponseWire>(payload_json)?;
            let domain =
                antecedent::io::causal_response_from_wire(&wire).map_err(serialization_error)?;
            let mut canonical =
                antecedent::io::causal_response_to_wire(&domain).map_err(serialization_error)?;
            canonical.coordinates = wire.coordinates;
            CausalPayloadWire::ResponseResult(Box::new(canonical))
        }
        "transport_identification" => {
            let wire = parse::<TransportIdentificationWire>(payload_json)?;
            let domain = antecedent::io::transport_identification_from_wire(&wire)
                .map_err(serialization_error)?;
            CausalPayloadWire::TransportIdentification(Box::new(
                antecedent::io::transport_identification_to_wire(&domain),
            ))
        }
        "transport_estimate" => {
            let wire = parse::<TransportEffectEstimateWire>(payload_json)?;
            let domain =
                antecedent::io::transport_effect_from_wire(&wire).map_err(serialization_error)?;
            CausalPayloadWire::TransportEstimate(Box::new(
                antecedent::io::transport_effect_to_wire(&domain).map_err(serialization_error)?,
            ))
        }
        "interference_estimate" => {
            let wire = parse::<InterferenceEstimateWire>(payload_json)?;
            let domain = antecedent::io::try_interference_estimate_from_wire(&wire)
                .map_err(serialization_error)?;
            CausalPayloadWire::InterferenceEstimate(Box::new(
                antecedent::io::interference_estimate_to_wire(&domain),
            ))
        }
        _ => {
            return Err(crate::serialization_err(format!(
                "unknown causal artifact payload kind {kind:?}"
            )));
        }
    })
}

fn payload_json(payload: &CausalPayloadWire) -> PyResult<String> {
    match payload {
        CausalPayloadWire::Query(value) => json(value),
        CausalPayloadWire::ResponseResult(value) => json(value),
        CausalPayloadWire::StaticResult(value) => json(value),
        CausalPayloadWire::TransportIdentification(value) => json(value),
        CausalPayloadWire::TransportEstimate(value) => json(value),
        CausalPayloadWire::InterferenceEstimate(value) => json(value),
    }
}

/// The frame of a transported view; its node kind in the study container is the marker.
const TRANSPORT_VIEW_PREFIX: &[u8] = b"ANTECEDENT-TRANSPORT-VIEW\x01";

/// Seal a transported view's JSON envelope as the study container its export returns.
///
/// The envelope is the object the view's writer assembled: the descriptive lineage and the
/// specialist artifacts it embeds. The frame and the container are written here, and the view
/// states no identity of its own for the container to carry.
#[pyfunction]
fn seal_transport_view<'py>(py: Python<'py>, envelope: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
    crate::catch_ffi(|| {
        let envelope = crate::bridge::admit_bytes(envelope)?;
        let metadata: serde_json::Value =
            serde_json::from_slice(envelope).map_err(serialization_error)?;
        if !metadata.is_object() {
            return Err(serialization_error("transported view artifact is not a JSON object"));
        }
        let mut framed = TRANSPORT_VIEW_PREFIX.to_vec();
        framed.extend_from_slice(envelope);
        let container = crate::transport_common::export_framed(
            TRANSPORT_VIEW_PREFIX,
            &serde_json::Value::Null,
            &framed,
        )?;
        Ok(PyBytes::new(py, &container))
    })
}

#[pyfunction]
#[pyo3(signature = (payload_kind, variable_names, payload_json, artifact_id, contract_json=None))]
fn encode_causal_artifact<'py>(
    py: Python<'py>,
    payload_kind: &str,
    variable_names: Vec<String>,
    payload_json: &str,
    artifact_id: &str,
    contract_json: Option<&str>,
) -> PyResult<Bound<'py, PyBytes>> {
    crate::catch_ffi(|| {
        if contract_json.is_some() && payload_kind != "analysis_result" {
            return Err(crate::serialization_err(
                "a contract belongs to an analysis_result artifact",
            ));
        }
        let artifact = if payload_kind == "analysis_result" {
            let result = parse::<antecedent::io::AnalysisResultWire>(payload_json)?;
            let contract = contract_json
                .map(parse::<antecedent::io::AnalysisResultContractWire>)
                .transpose()?;
            antecedent::io::encode_analysis_result_artifact_with_contract(
                &result,
                variable_names,
                artifact_id,
                contract.as_ref(),
            )
        } else {
            let payload = parse_payload(payload_kind, payload_json)?;
            encode_causal_payload_artifact(&payload, variable_names, artifact_id)
        }
        .map_err(serialization_error)?;
        let mut bytes = Vec::new();
        artifact.write_to(&mut bytes).map_err(serialization_error)?;
        // An analysis result is saved as the study container every consumer opens; the
        // other payload kinds are the causal artifact itself.
        if payload_kind == "analysis_result" {
            bytes = unidentified_analysis_container(&bytes)?;
        }
        // Return real Python `bytes`, not the `list[int]` PyO3 would produce from
        // a bare `Vec<u8>` return type -- callers (and the `antecedent.artifacts`
        // wire format) depend on `isinstance(..., bytes)`.
        Ok(PyBytes::new(py, &bytes))
    })
}

/// A provider result or external callback output, read structurally.
///
/// The payload is the declared header: a `verified_extension` trust here is a
/// producer's claim, believed only by the registry that holds its evidence.
fn decode_external_frame(bytes: &[u8]) -> PyResult<Option<DecodedCausalArtifact>> {
    use antecedent::io::external_callback_artifact::ExternalCallbackArtifact;
    use antecedent::io::provider_envelope::{inspect_provider_envelope, is_provider_envelope};

    let stable = antecedent::io::STABLE_FORMAT;
    if is_provider_envelope(bytes) {
        let envelope = inspect_provider_envelope(bytes).map_err(serialization_error)?;
        return Ok(Some(DecodedCausalArtifact {
            artifact_id: envelope.header.artifact_id(),
            format_major: stable.major,
            format_minor: stable.minor,
            payload_kind: "provider_result".into(),
            variable_names: Vec::new(),
            payload_json: json(&envelope.header)?,
            contract_json: None,
        }));
    }
    if ExternalCallbackArtifact::recognizes(bytes) {
        let callback =
            ExternalCallbackArtifact::inspect_in(bytes, &crate::execution_api::context(0))
                .map_err(serialization_error)?;
        let payload = serde_json::json!({
            "request_digest": antecedent::identity::to_hex(&callback.request_digest),
            "provider_digest": antecedent::identity::to_hex(&callback.provider_digest),
            "policy": callback.policy,
            "identity": callback.identity,
            "claim_blake3": antecedent::identity::blake3_hex(&callback.artifact),
        });
        return Ok(Some(DecodedCausalArtifact {
            artifact_id: callback.artifact_id(),
            format_major: stable.major,
            format_minor: stable.minor,
            payload_kind: "external_callback".into(),
            variable_names: Vec::new(),
            payload_json: json(&payload)?,
            contract_json: None,
        }));
    }
    Ok(None)
}

/// Inspect and checksum a container without invoking any scientific consumer.
/// The byte ceiling an untrusted artifact is admitted under: the memory limit when one is set,
/// otherwise the untrusted-artifact default. Python entries that parse caller text use it before
/// allocating an object tree.
#[pyfunction]
#[pyo3(signature = (memory_bytes=None))]
fn untrusted_artifact_ceiling(memory_bytes: Option<u64>) -> usize {
    antecedent::io::artifact_admission::artifact_byte_ceiling_for(memory_bytes)
}

#[pyfunction]
fn inspect_artifact_container(bytes: &[u8]) -> PyResult<String> {
    inspect_container_metadata(bytes, 0)
}

fn inspect_container_metadata(bytes: &[u8], depth: usize) -> PyResult<String> {
    use antecedent::io::EncodedArtifact;
    use antecedent::io::reader::ArtifactReader;
    use std::io::Cursor;
    crate::transport_common::refuse_untrusted_artifact(bytes.len(), None, "artifact")?;
    if depth > 8 {
        return Err(serialization_error("artifact framing exceeds the inspection depth limit"));
    }
    if bytes.starts_with(antecedent::io::bayesian_prior_recalc_artifact::BOUND_PRIOR_MAGIC) {
        let source =
            antecedent::io::bayesian_prior_recalc_artifact::BoundBayesianPriorWire::decode_in(
                bytes,
                &crate::execution_api::context(0),
            )
            .map_err(serialization_error)?;
        // Framing and retained metadata only. Posterior authority requires the
        // scientific source replay performed by the Bayesian prior consumer.
        return json(&serde_json::json!({
            "manifest": {"artifact_kind": {"other": "bound_bayesian_prior_source_v1"}},
            "metadata": {
                "source_snapshot": blake3::Hash::from(source.source_snapshot).to_hex().to_string(),
                "columns": source.columns.len(), "draws": source.draws,
                "seed": source.seed, "posterior_bytes": source.posterior.len(),
            },
        }));
    }
    if bytes.starts_with(b"ANTSTALEBASE1") {
        return json(&serde_json::json!({
            "manifest": {"artifact_kind": {"other": "staleness_baseline_v1"}},
            "metadata": {"encoded_payload_bytes": bytes.len() - 13, "validation": "requires_consumer"},
        }));
    }
    if bytes.starts_with(b"ANTECEDENT-") {
        let delimiter = bytes
            .iter()
            .position(|byte| *byte == 1)
            .ok_or_else(|| serialization_error("artifact frame has no version delimiter"))?;
        let marker = std::str::from_utf8(&bytes[..delimiter]).map_err(serialization_error)?;
        if !marker.bytes().all(|byte| byte.is_ascii_uppercase() || byte == b'-') {
            return Err(serialization_error("invalid artifact frame marker"));
        }
        let payload = &bytes[delimiter + 1..];
        // Temporal extension frames contain their container directly. Other
        // released frames carry the schema names and an inner container as CBOR.
        if marker == "ANTECEDENT-TRANSPORT-VIEW" {
            let metadata: serde_json::Value =
                serde_json::from_slice(payload).map_err(serialization_error)?;
            if !metadata.is_object() {
                return Err(serialization_error("transported view artifact is not a JSON object"));
            }
            return json(&serde_json::json!({
                "manifest": {"artifact_kind": {"other": marker}, "frame_version": 1},
                "metadata": {"envelope": metadata},
            }));
        }
        if matches!(marker, "ANTECEDENT-PERIOD-REFRESH" | "ANTECEDENT-PERIOD-REFRESH-SUMMARY") {
            // These frames prefix a raw scientific record, rather than a schema tuple.
            // Inspection recognizes framing only. Parsing row blocks and verifying the
            // seal belong to the independent consumer, keeping this metadata bounded.
            return json(&serde_json::json!({
                "manifest": {"artifact_kind": {"other": marker}, "frame_version": 1},
                "metadata": {"encoded_payload_bytes": payload.len(), "validation": "requires_consumer"},
            }));
        }
        let (names, inner) = if marker.starts_with("ANTECEDENT-TEMPORAL-")
            || matches!(marker, "ANTECEDENT-LEARNED-TRIAL" | "ANTECEDENT-SCENARIO-COVARIANCE")
        {
            (Vec::<String>::new(), payload.to_vec())
        } else {
            antecedent::io::convert::from_cbor::<(Vec<String>, Vec<u8>)>(payload)
                .map_err(serialization_error)?
        };
        let inspected: serde_json::Value =
            serde_json::from_str(&inspect_container_metadata(&inner, depth + 1)?)
                .map_err(serialization_error)?;
        return json(&serde_json::json!({
            "manifest": {"artifact_kind": {"other": marker}, "frame_version": 1},
            "metadata": {"variable_names": names, "inner": inspected},
        }));
    }
    if !bytes.starts_with(antecedent::io::container::MAGIC) {
        if antecedent::io::array_fit_artifact::inspect_array_fit_header(bytes)
            .map_err(serialization_error)?
        {
            return json(&serde_json::json!({
                "manifest": {"artifact_kind": {"other": "array_fit_replay_v1"}},
                "metadata": {"encoded_payload_bytes": bytes.len(), "validation": "requires_independent_refit"},
            }));
        }
        let metadata: serde_json::Value =
            antecedent::io::convert::from_cbor(bytes).map_err(serialization_error)?;
        let kind = metadata
            .get("required_features")
            .and_then(|v| v.as_array())
            .and_then(|features| features.first())
            .and_then(|v| v.as_str())
            .or_else(|| metadata.get("format").and_then(serde_json::Value::as_str))
            .or_else(|| {
                metadata
                    .get("version")
                    .filter(|version| version.is_number())
                    .map(|_| "unregistered_cbor")
            })
            .ok_or_else(|| {
                serialization_error("CBOR artifact has no format or required feature discriminator")
            })?;
        return json(&serde_json::json!({
            "manifest": {"artifact_kind": {"other": kind}, "format_version": metadata.get("version")},
            "metadata": {"body": metadata},
        }));
    }
    let reader = ArtifactReader::open_seek(Cursor::new(bytes)).map_err(serialization_error)?;
    let wanted = reader
        .manifest()
        .sections
        .iter()
        .filter(|section| section.id.contains("meta") || section.id.contains("header"))
        .map(|section| section.id.as_str())
        .collect::<std::collections::HashSet<_>>();
    let mut cursor = Cursor::new(bytes);
    let artifact =
        EncodedArtifact::read_selective(&mut cursor, &wanted).map_err(serialization_error)?;
    if cursor.position() != bytes.len() as u64 {
        return Err(serialization_error("trailing bytes after artifact container"));
    }
    let metadata = artifact
        .sections
        .iter()
        .filter_map(|section| {
            antecedent::io::convert::from_cbor::<serde_json::Value>(&section.data)
                .ok()
                .map(|value| (section.id.clone(), value))
        })
        .collect::<serde_json::Map<_, _>>();
    json(&serde_json::json!({"manifest": artifact.manifest, "metadata": metadata}))
}

/// The family kind the Python exporter wraps an analysis result under (`_workflow.py`).
const ANALYSIS_RESULT_KIND: &str = "analysis_result";

/// The family kinds a generic causal-artifact loader reads, as the Python exporters wrap them:
/// causal payloads, analysis results, provider results and external callbacks.
const CAUSAL_FAMILY_KINDS: [&str; 4] =
    ["causal_payload", ANALYSIS_RESULT_KIND, "provider_result_v1", "external_callback_v1"];

/// The family a study container holds, opened under its own declared kind when that is one the
/// generic loader reads; `None` for bytes that are no such container (a reader refuses those).
fn open_causal_family(bytes: &[u8]) -> PyResult<Option<Vec<u8>>> {
    let Some(kind) = antecedent::io::compiled_study::family_artifact_kind(bytes) else {
        return Ok(None);
    };
    if !CAUSAL_FAMILY_KINDS.contains(&kind.as_str()) {
        return Ok(None);
    }
    crate::bridge::family_input(bytes, &kind).map(Some)
}

#[pyfunction]
#[pyo3(signature = (bytes, retained_identity=None))]
fn decode_causal_artifact(
    bytes: &[u8],
    retained_identity: Option<&str>,
) -> PyResult<DecodedCausalArtifact> {
    let retained = crate::retained_artifact_api::retained(retained_identity)?;
    crate::catch_ffi(|| {
        if let Some(retained) = &retained {
            antecedent::io::bind_retained_artifact(bytes, retained).map_err(serialization_error)?;
        }
        // A study container is opened under the kind of the one family it holds; the retained
        // identity was bound to the container above, so the family reader binds none of its own.
        let family = open_causal_family(bytes)?;
        let (bytes, retained) = match &family {
            Some(family) => (family.as_slice(), None),
            None => (bytes, retained.as_ref()),
        };
        if let Some(external) = decode_external_frame(bytes)? {
            return Ok(external);
        }
        let payload = match &retained {
            Some(retained) => {
                antecedent::io::decode_causal_payload_artifact_expecting(bytes, retained)
            }
            #[allow(
                deprecated,
                reason = "the unbound Python loader warns and stays reachable until 4.0"
            )]
            None => antecedent::io::decode_causal_payload_artifact(bytes),
        };
        let Ok((artifact, header, payload)) = payload else {
            let analysis = match &retained {
                Some(retained) => {
                    antecedent::io::decode_analysis_result_artifact_expecting(bytes, retained)
                }
                #[allow(
                    deprecated,
                    reason = "the unbound Python loader warns and stays reachable until 4.0"
                )]
                None => antecedent::io::decode_analysis_result_artifact(bytes),
            };
            let (artifact, header, payload) = analysis.map_err(serialization_error)?;
            let contract_json = match antecedent::io::decode_analysis_result_contract(&artifact) {
                Ok(Some(contract)) => Some(json(&contract)?),
                Ok(None) => None,
                Err(err) => return Err(serialization_error(err)),
            };
            return Ok(DecodedCausalArtifact {
                artifact_id: artifact.manifest.artifact_id,
                format_major: artifact.manifest.format_version.major,
                format_minor: artifact.manifest.format_version.minor,
                payload_kind: "analysis_result".into(),
                variable_names: header.variable_names,
                payload_json: json(&payload)?,
                contract_json,
            });
        };
        Ok(DecodedCausalArtifact {
            artifact_id: artifact.manifest.artifact_id,
            format_major: artifact.manifest.format_version.major,
            format_minor: artifact.manifest.format_version.minor,
            payload_kind: match header.payload_kind {
                antecedent::io::CausalPayloadKind::Query => "query",
                antecedent::io::CausalPayloadKind::ResponseResult => "response_result",
                antecedent::io::CausalPayloadKind::StaticResult => "static_result",
                antecedent::io::CausalPayloadKind::TransportIdentification => {
                    "transport_identification"
                }
                antecedent::io::CausalPayloadKind::TransportEstimate => "transport_estimate",
                antecedent::io::CausalPayloadKind::InterferenceEstimate => "interference_estimate",
            }
            .into(),
            variable_names: header.variable_names,
            payload_json: payload_json(&payload)?,
            contract_json: None,
        })
    })
}

/// Load an analysis result and check it is intact; with `replay`, also recompute its numbers.
///
/// Loading is cheap and replays nothing. `replay` is for a result that did not come from this
/// process, and runs under the requested-replay bounds.
#[pyfunction]
#[pyo3(signature = (bytes, replay=false, retained_identity=None))]
fn accept_analysis_result_contract(
    bytes: &[u8],
    replay: bool,
    retained_identity: Option<&str>,
) -> PyResult<std::collections::HashMap<String, String>> {
    let retained = crate::retained_artifact_api::retained(retained_identity)?;
    crate::catch_ffi(|| {
        // The retained identity is of the container the caller holds: bind it there, then read
        // the analysis result the container wraps.
        if let Some(retained) = &retained {
            antecedent::io::bind_retained_artifact(bytes, retained).map_err(serialization_error)?;
        }
        let family = crate::bridge::family_input(bytes, ANALYSIS_RESULT_KIND)?;
        let load = load_analysis_result(&family, None)?;
        let join = |reasons: &[std::sync::Arc<str>]| {
            reasons.iter().map(std::string::ToString::to_string).collect::<Vec<_>>().join(",")
        };
        let mut out = std::collections::HashMap::new();
        out.insert("intact".into(), load.is_intact().to_string());
        out.insert("integrity".into(), join(&load.integrity));
        if replay {
            let report = antecedent::io::replay_loaded_result(
                &load,
                &antecedent::io::ReplayOptions::default(),
            )
            .map_err(serialization_error)?;
            out.insert("replayed".into(), report.replayed().to_string());
            out.insert("not_replayable".into(), join(&report.not_replayable));
            out.insert("mismatches".into(), join(&report.mismatches));
        }
        if let Some(contract) = &load.contract {
            out.insert(
                "program".into(),
                antecedent::identity::to_hex(&contract.identities.program),
            );
            out.insert("target".into(), antecedent::identity::to_hex(&contract.identities.target));
            out.insert("graph_class".into(), contract.graph_class.clone());
            out.insert("variable_names".into(), contract.target.schema.variable_names().join(","));
            for (key, value) in executed_functional_labels(&contract.target.query) {
                out.insert(key, value);
            }
        }
        Ok(out)
    })
}

/// The provenance records an analysis-result artifact carries for its executed route, as JSON.
///
/// `None` when the artifact carries no section bound to its contract. Descriptive: reading it
/// is separate from loading and replay, and takes no part in either.
#[pyfunction]
fn analysis_result_method_provenance_json(bytes: &[u8]) -> PyResult<Option<String>> {
    crate::catch_ffi(|| {
        let bytes = crate::bridge::family_input(bytes, ANALYSIS_RESULT_KIND)?;
        carried_method_provenance(&bytes)
            .map(|provenance| {
                serde_json::to_string(&provenance)
                    .map_err(|error| crate::value_err(error.to_string()))
            })
            .transpose()
    })
}

/// What the measurement records of the unit an analysis-result artifact's producer ran under
/// say about its products, as JSON. An artifact that records no unit (every artifact written
/// before the section existed, or one that is not an analysis result) gives the measurement
/// of a result decided under no unit. Descriptive, like the provenance read.
#[pyfunction]
fn analysis_result_measurement_json(bytes: &[u8]) -> PyResult<String> {
    crate::catch_ffi(|| {
        let bytes = crate::bridge::family_input(bytes, ANALYSIS_RESULT_KIND)?;
        // A descriptive read of an artifact its caller already admitted (or produced); it
        // admits nothing itself.
        #[allow(deprecated, reason = "descriptive read of an artifact the caller already admitted")]
        let decoded = antecedent::io::decode_analysis_result_artifact(&bytes);
        let measurement =
            decoded.ok().map_or_else(antecedent::Measurement::without_unit, |(artifact, _, _)| {
                antecedent::io::measurement_unit_section::carried_measurement(&artifact)
            });
        Ok(crate::measurement_api::measurement_json(&measurement))
    })
}

/// Read the producer's method snapshot using the same binding check as Rust replay.
fn carried_method_provenance(
    bytes: &[u8],
) -> Option<antecedent::io::method_provenance::MethodProvenanceWire> {
    // A descriptive read of an artifact its caller already admitted (or produced); it admits
    // nothing itself.
    #[allow(deprecated, reason = "descriptive read of an artifact the caller already admitted")]
    let decoded = antecedent::io::decode_analysis_result_artifact(bytes);
    let (artifact, _, _) = decoded.ok()?;
    let contract = antecedent::io::decode_analysis_result_contract(&artifact).ok()??;
    antecedent::io::method_provenance::decode_method_provenance_section(
        &artifact,
        contract.identifier.as_deref(),
        contract.estimator.as_deref(),
    )
    .ok()
    .flatten()
}

#[pyfunction(name = "encode_external_estimate_claim")]
#[pyo3(signature = (*, learner, config, payload, names, treatment, outcome, identifier, status, confounders, identification=None, data_snapshot=None, snapshot_payload=None, scalar_value=None, value_types=None, contrast=None, modifiers=None))]
#[allow(clippy::too_many_arguments)]
fn encode_external_estimate_claim_py<'py>(
    py: Python<'py>,
    learner: &str,
    config: &[u8],
    payload: &[u8],
    names: Vec<String>,
    treatment: &str,
    outcome: &str,
    identifier: &str,
    status: &str,
    confounders: Vec<String>,
    identification: Option<&str>,
    data_snapshot: Option<&str>,
    snapshot_payload: Option<&[u8]>,
    scalar_value: Option<f64>,
    value_types: Option<Vec<String>>,
    contrast: Option<(f64, f64)>,
    modifiers: Option<Vec<String>>,
) -> PyResult<Bound<'py, PyBytes>> {
    let value_types = value_types
        .unwrap_or_default()
        .iter()
        .map(|name| match name.as_str() {
            "continuous" => Ok(antecedent::schema::ValueType::Continuous),
            "binary" => Ok(antecedent::schema::ValueType::Binary),
            "count" => Ok(antecedent::schema::ValueType::Count),
            other => Err(serialization_error(format!(
                "unsupported value type `{other}` (use continuous, binary or count)"
            ))),
        })
        .collect::<PyResult<Vec<_>>>()?;
    let identification =
        identification.map(parse_digest_hex).transpose().map_err(serialization_error)?;
    let data_snapshot = match data_snapshot {
        Some(hex) => parse_digest_hex(hex).map_err(serialization_error)?,
        None => *antecedent::identity::digest_bytes(
            "antecedent.external_estimate.data_snapshot.v1",
            snapshot_payload.unwrap_or(b""),
        )
        .as_bytes(),
    };
    let bytes = encode_external_estimate_claim(&ExternalEstimateAttach {
        learner: learner.into(),
        config: config.to_vec(),
        payload: payload.to_vec(),
        names,
        treatment: treatment.into(),
        outcome: outcome.into(),
        confounders,
        identifier: identifier.into(),
        status: status.into(),
        identification,
        data_snapshot,
        scalar_value,
        value_types,
        contrast,
        modifiers: modifiers.unwrap_or_default(),
    })
    .map_err(serialization_error)?;
    let container = claim_analysis_container(&bytes)?;
    Ok(PyBytes::new(py, &container))
}

/// An analysis result that retains its claim as the study container holding it: no program and no
/// data snapshot of its own. The identity is the executed claim read back from the result.
pub(crate) fn claim_analysis_container(bytes: &[u8]) -> PyResult<Vec<u8>> {
    #[allow(deprecated, reason = "reads back the result this call was handed")]
    let claim_id = antecedent::io::decode_analysis_result_artifact(bytes)
        .ok()
        .and_then(|(artifact, _, _)| {
            antecedent::io::decode_analysis_result_contract(&artifact).ok()
        })
        .flatten()
        .and_then(|contract| contract.claim)
        .map(|claim| claim.claim_id.iter().map(|byte| format!("{byte:02x}")).collect::<String>());
    let identity = serde_json::json!({
        "claim_id": claim_id,
        "data_snapshot_id": null,
        "program_id": null,
    });
    crate::bridge::family_output(ANALYSIS_RESULT_KIND, &identity, bytes)
}

/// An analysis result that states no identity of its own (no program, claim or data snapshot) as
/// the study container holding it.
pub(crate) fn unidentified_analysis_container(bytes: &[u8]) -> PyResult<Vec<u8>> {
    let identity = serde_json::json!({
        "claim_id": null,
        "data_snapshot_id": null,
        "program_id": null,
    });
    crate::bridge::family_output(ANALYSIS_RESULT_KIND, &identity, bytes)
}

fn checked_feature_names(names: &[String], features: &[u32]) -> Option<Vec<String>> {
    features.iter().map(|id| names.get(*id as usize).cloned()).collect()
}

/// A replayed parent claim and its immutable provider-independent predictor.
#[pyclass(frozen, skip_from_py_object)]
struct FittedEffectModel {
    model: antecedent::estimate::FittedEffect,
    bytes: Vec<u8>,
    #[pyo3(get)]
    features: Vec<String>,
    #[pyo3(get)]
    parent_claim: String,
}

#[pymethods]
impl FittedEffectModel {
    #[staticmethod]
    #[pyo3(signature = (bytes, retained_identity=None))]
    fn load(bytes: &[u8], retained_identity: Option<&str>) -> PyResult<Self> {
        let retained = crate::retained_artifact_api::retained(retained_identity)?;
        crate::catch_ffi(|| {
            // The retained identity is of the container the caller holds: bind it there, then
            // read the analysis result the container wraps.
            if let Some(retained) = &retained {
                antecedent::io::bind_retained_artifact(bytes, retained)
                    .map_err(serialization_error)?;
            }
            let family = crate::bridge::family_input(bytes, ANALYSIS_RESULT_KIND)?;
            let load = load_analysis_result(family.as_slice(), None)?;
            let report = antecedent::io::replay_loaded_result(
                &load,
                &antecedent::io::ReplayOptions::default(),
            )
            .map_err(serialization_error)?;
            if !report.replayed() {
                return Err(serialization_error(
                    "fitted prediction requires a parent claim that replays",
                ));
            }
            let claim = load.contract.as_ref().and_then(|c| c.claim.as_ref()).ok_or_else(|| {
                serialization_error("fitted prediction requires an executed claim")
            })?;
            let model =
                load.body.fitted_effect.as_deref().cloned().ok_or_else(|| {
                    serialization_error("this result has no portable fitted effect")
                })?;
            model.validate().map_err(serialization_error)?;
            let features = checked_feature_names(&load.header.variable_names, &model.features)
                .ok_or_else(|| {
                    serialization_error("fitted effect feature is outside the header name frame")
                })?;
            Ok(Self {
                model,
                // The container the caller loaded is what the model exports again.
                bytes: bytes.to_vec(),
                features,
                parent_claim: antecedent::identity::to_hex(&claim.claim_id),
            })
        })
    }

    /// Predict from NumPy feature columns without copying them into Python lists.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        columns: Vec<NumericColumn<'py>>,
        nrows: usize,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        crate::catch_ffi(|| {
            let ids: Vec<_> = self
                .model
                .features
                .iter()
                .map(|v| antecedent::prelude::VariableId::from_raw(*v))
                .collect();
            // Shapes come from the array metadata; nothing is copied before they agree and
            // the context has funded the copies.
            if columns.len() != ids.len() {
                return Err(crate::value_err(format!(
                    "prediction takes {} feature columns, got {}",
                    ids.len(),
                    columns.len()
                )));
            }
            if let Some(index) = columns.iter().position(|c| c.len() != nrows) {
                return Err(crate::value_err(format!(
                    "prediction column {index} has {} rows, not {nrows}",
                    columns[index].len()
                )));
            }
            let ctx = crate::execution_api::context(0);
            let _lease = crate::ingest::retain_column_copies(&ctx, &columns)?;
            // Snapshot every column while attached: Python arrays may be mutated by another
            // thread once prediction releases the interpreter.
            let owned = columns
                .iter()
                .enumerate()
                .map(|(index, column)| {
                    column.owned(&format!("prediction column {index}")).map(|(values, _)| values)
                })
                .collect::<PyResult<Vec<_>>>()?;
            let slices: Vec<&[f64]> = owned.iter().map(|column| &column[..]).collect();
            let values = py.detach(|| {
                self.model.predict(&ids, &slices, nrows, &ctx).map_err(serialization_error)
            })?;
            Ok(PyArray1::from_vec(py, values))
        })
    }

    fn export<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.bytes)
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<DecodedCausalArtifact>()?;
    m.add_class::<FittedEffectModel>()?;
    m.add_function(wrap_pyfunction!(encode_causal_artifact, m)?)?;
    m.add_function(wrap_pyfunction!(seal_transport_view, m)?)?;
    m.add_function(wrap_pyfunction!(decode_causal_artifact, m)?)?;
    m.add_function(wrap_pyfunction!(inspect_artifact_container, m)?)?;
    m.add_function(wrap_pyfunction!(untrusted_artifact_ceiling, m)?)?;
    m.add_function(wrap_pyfunction!(accept_analysis_result_contract, m)?)?;
    m.add_function(wrap_pyfunction!(analysis_result_method_provenance_json, m)?)?;
    m.add_function(wrap_pyfunction!(analysis_result_measurement_json, m)?)?;
    m.add_function(wrap_pyfunction!(encode_external_estimate_claim_py, m)?)?;
    Ok(())
}

/// Load an analysis result through its bound form when the Python caller passed a retained
/// identity, and through the deprecated unbound form otherwise (the Python wrapper has warned).
fn load_analysis_result(
    bytes: &[u8],
    retained: Option<&antecedent::io::RetainedArtifactIdentity>,
) -> PyResult<antecedent::io::AnalysisResultLoad> {
    match retained {
        Some(retained) => antecedent::io::load_analysis_result_expecting(bytes, retained),
        #[allow(
            deprecated,
            reason = "the unbound Python loader warns and stays reachable until 4.0"
        )]
        None => antecedent::io::load_analysis_result(bytes),
    }
    .map_err(serialization_error)
}

#[cfg(test)]
mod fitted_feature_name_tests {
    use super::checked_feature_names;

    #[test]
    fn fitted_feature_names_preserve_order_and_reject_unknown_ids() {
        let names = vec!["x".to_owned(), "y".to_owned()];
        assert_eq!(checked_feature_names(&names, &[1, 0]), Some(vec!["y".into(), "x".into()]));
        assert_eq!(checked_feature_names(&names, &[2]), None);
        assert_eq!(checked_feature_names(&names, &[u32::MAX]), None);
    }
}
