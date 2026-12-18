//! Python bridge for a format 0.7 saved study.

use antecedent::io::compiled_study::{self, StudyBody, StudyParts};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use serde_json::json;

fn same_length(label: &str, got: usize, expected: usize) -> PyResult<()> {
    if got == expected {
        Ok(())
    } else {
        Err(crate::value_err(format!("{label} has {got} entries; {expected} roles were given")))
    }
}

/// Write a compiled study. Returns `(bytes, expected_identity)`.
///
/// An empty string in `external_uris` stores that role inline.
#[pyfunction]
#[pyo3(signature = (invariant, roles, bodies, external_uris, required, summary_only, names, claim=None))]
fn write_compiled_study(
    py: Python<'_>,
    invariant: &[u8],
    roles: Vec<String>,
    bodies: Vec<Vec<u8>>,
    external_uris: Vec<String>,
    required: Vec<bool>,
    summary_only: Vec<bool>,
    names: Vec<Vec<String>>,
    claim: Option<&[u8]>,
) -> PyResult<(Py<PyBytes>, String)> {
    let count = roles.len();
    same_length("bodies", bodies.len(), count)?;
    same_length("external_uris", external_uris.len(), count)?;
    same_length("required", required.len(), count)?;
    same_length("summary_only", summary_only.len(), count)?;
    same_length("names", names.len(), count)?;
    let stored: Vec<StudyBody> = roles
        .into_iter()
        .zip(bodies)
        .zip(external_uris)
        .zip(required)
        .zip(summary_only)
        .zip(names)
        .map(|(((((role, bytes), uri), required), summary_only), names)| StudyBody {
            role,
            bytes,
            external_uri: if uri.is_empty() { None } else { Some(uri) },
            required,
            summary_only,
            names,
        })
        .collect();
    let written = compiled_study::write(StudyParts { invariant, bodies: &stored, claim })
        .map_err(crate::value_err_display)?;
    Ok((PyBytes::new(py, &written.bytes).unbind(), written.expected_identity))
}

/// Open a compiled study.
///
/// `resolved_uris` and `resolved_bodies` are the resolver's answer for external
/// placements. A missing URI leaves that required body unresolved. Returns
/// `(status_json, invariant, roles, bodies)`.
#[pyfunction]
#[pyo3(signature = (data, expected_identity, resolved_uris=None, resolved_bodies=None, caller_supplied=false, retained_container_identity=None))]
#[allow(
    clippy::type_complexity,
    reason = "the tuple is the documented Python shape of the opened study"
)]
fn open_compiled_study(
    py: Python<'_>,
    data: &[u8],
    expected_identity: Option<&str>,
    resolved_uris: Option<Vec<String>>,
    resolved_bodies: Option<Vec<Vec<u8>>>,
    caller_supplied: bool,
    retained_container_identity: Option<String>,
) -> PyResult<(String, Py<PyBytes>, Vec<String>, Vec<Py<PyBytes>>)> {
    // The deprecated integrity-only load retained no identity: the bytes' own invariant binds.
    let unbound;
    let expected_identity = if let Some(identity) = expected_identity {
        identity
    } else {
        unbound = compiled_study::unbound_invariant_identity(data)
            .map_err(crate::value_err_display)?
            .to_hex();
        unbound.as_str()
    };
    let resolved = match (resolved_uris, resolved_bodies) {
        (None, None) => Vec::new(),
        (Some(uris), Some(bodies)) if uris.len() == bodies.len() => {
            uris.into_iter().zip(bodies).collect::<Vec<_>>()
        }
        _ => {
            return Err(crate::value_err(
                "resolved_uris and resolved_bodies must be the same length",
            ));
        }
    };
    let container = retained_container_identity
        .as_deref()
        .map(antecedent::io::RetainedArtifactIdentity::from_hex)
        .transpose()
        .map_err(crate::value_err_display)?;
    let invariant_identity = container
        .as_ref()
        .map(|_| antecedent::io::RetainedArtifactIdentity::from_hex(expected_identity))
        .transpose()
        .map_err(crate::value_err_display)?;
    let opened = crate::detach_catch(py, || {
        let resolve = |uri: &str| {
            resolved.iter().find(|(candidate, _)| candidate == uri).map(|(_, body)| body.clone())
        };
        // A container identity the consumer retained is checked against the bytes before the
        // invariant is read; without one, the invariant identity alone binds the study.
        match (&container, &invariant_identity) {
            (Some(container), Some(invariant)) => {
                compiled_study::open_retained(data, container, invariant, &resolve, caller_supplied)
            }
            _ => compiled_study::open(data, expected_identity, &resolve, caller_supplied),
        }
        .map_err(crate::value_err_display)
    })?;
    let status = json!({
        "resumable": opened.resumable,
        "unresolved": opened.unresolved.iter().map(|item| json!({
            "role": item.role,
            "uri": item.uri,
        })).collect::<Vec<_>>(),
        "layer5_bytes": opened.layer5_bytes,
        "estimate": opened.estimate,
        "claim_intact": opened.claim.as_ref().map(antecedent::io::AnalysisResultLoad::is_intact),
        "claim_estimate": opened.claim.as_ref().and_then(|claim| claim.body.estimate),
        "refit_refused": opened.refit_refused,
        "callback_requires_caller": opened.callback_requires_caller,
        "callback_live": opened.callback_live,
    });
    let mut roles = Vec::new();
    let mut bodies = Vec::new();
    for (role, bytes) in &opened.bodies {
        roles.push(role.clone());
        bodies.push(PyBytes::new(py, bytes).unbind());
    }
    let invariant = PyBytes::new(py, &opened.invariant).unbind();
    Ok((status.to_string(), invariant, roles, bodies))
}

/// Open a saved-study container and return everything it holds.
///
/// Returns `(status_json, sections)`. `status_json` carries the seals, statements, nodes and
/// edges; `sections` maps `invariant`, `plan`, `body:<role>`, `source:<id>`, `embedded:<id>` and
/// `value:<id>` to bytes. The byte ceiling is the ambient memory limit. An embedded node is
/// returned with the identity it declares and is not yet verified: the Python reader runs the
/// family's own consumer on every embedded node before it hands the study out.
#[pyfunction]
#[pyo3(signature = (data, expected_identity, resolved_uris=None, resolved_bodies=None, retained_container_identity=None))]
fn open_study_container<'py>(
    py: Python<'py>,
    data: &[u8],
    expected_identity: Option<&str>,
    resolved_uris: Option<Vec<String>>,
    resolved_bodies: Option<Vec<Vec<u8>>>,
    retained_container_identity: Option<String>,
) -> PyResult<(String, Bound<'py, PyDict>)> {
    use antecedent::io::study_node::NodeSource;
    let resolved = match (resolved_uris, resolved_bodies) {
        (None, None) => Vec::new(),
        (Some(uris), Some(bodies)) if uris.len() == bodies.len() => {
            uris.into_iter().zip(bodies).collect::<Vec<_>>()
        }
        _ => {
            return Err(crate::value_err(
                "resolved_uris and resolved_bodies must be the same length",
            ));
        }
    };
    let invariant_identity = match expected_identity {
        Some(identity) => antecedent::io::RetainedArtifactIdentity::from_hex(identity)
            .map_err(crate::value_err_display)?,
        // The deprecated integrity-only load: no identity was retained for these bytes.
        None => {
            compiled_study::unbound_invariant_identity(data).map_err(crate::value_err_display)?
        }
    };
    let container = retained_container_identity
        .as_deref()
        .map(antecedent::io::RetainedArtifactIdentity::from_hex)
        .transpose()
        .map_err(crate::value_err_display)?;
    let limits = antecedent::io::container::ContainerLimits::for_byte_ceiling(
        antecedent::io::artifact_admission::artifact_byte_ceiling_ambient(),
    );
    let opened = crate::detach_catch(py, || {
        let resolve = |uri: &str| {
            resolved.iter().find(|(candidate, _)| candidate == uri).map(|(_, body)| body.clone())
        };
        // The consumer of an embedded node is the family's own Python reader, which runs
        // before the study is returned; here the declared identity is carried through.
        let carry = |_: &str, declared: &str, _: &[u8]| Some(Ok(declared.to_owned()));
        let open = |bound: &[u8]| {
            compiled_study::open_expecting_within(
                bound,
                &invariant_identity,
                &resolve,
                false,
                &limits,
                &carry,
            )
        };
        match &container {
            Some(container) => antecedent::io::load_expecting(data, container, open),
            None => open(data),
        }
        .map_err(crate::value_err_display)
    })?;
    let nodes: Vec<_> = opened
        .nodes
        .iter()
        .map(|node| {
            let (source, reference) = match &node.source {
                NodeSource::Embedded { .. } => ("embedded", serde_json::Value::Null),
                NodeSource::Reference { identity, requires } => (
                    "reference",
                    json!({
                        "identity": identity,
                        "requires": serde_json::to_value(requires).unwrap_or_default(),
                    }),
                ),
            };
            json!({
                "id": node.id,
                "kind": node.kind,
                "identity": node.identity,
                "source": source,
                "reference": reference,
                "facts": node.facts,
                "inspected": node.inspected,
            })
        })
        .collect();
    let status = json!({
        "unresolved": opened.unresolved.iter().map(|item| json!({
            "role": item.role,
            "uri": item.uri,
        })).collect::<Vec<_>>(),
        "claim_intact": opened.claim.as_ref().map(antecedent::io::AnalysisResultLoad::is_intact),
        "claim_estimate": opened.claim.as_ref().and_then(|claim| claim.body.estimate),
        "seals": opened.seals.iter().map(|seal| json!({
            "node": seal.node,
            "law_identity": seal.law_identity,
            "content_digest": seal.content_digest,
            "terminal": seal.terminal,
        })).collect::<Vec<_>>(),
        "statements": opened.statements.iter().map(|statement| json!({
            "node": statement.node,
            "standing": statement.standing,
            "text": statement.text,
        })).collect::<Vec<_>>(),
        "nodes": nodes,
        "edges": opened.edges.iter().map(|edge| json!({
            "from": edge.from,
            "to": edge.to,
            "upstream_digest": edge.upstream_digest,
        })).collect::<Vec<_>>(),
        "has_plan": opened.plan.is_some(),
        "digest_scheme": opened.digest_scheme,
        "family": compiled_study::family_node(&opened).map(|node| json!({
            "kind": node.kind,
            "identity": node.identity,
        })),
    });
    let sections = PyDict::new(py);
    sections.set_item("invariant", PyBytes::new(py, &opened.invariant))?;
    if let Some(plan) = &opened.plan {
        sections.set_item("plan", PyBytes::new(py, plan))?;
    }
    for (role, bytes) in &opened.bodies {
        sections.set_item(format!("body:{role}"), PyBytes::new(py, bytes))?;
    }
    for (id, bytes) in &opened.sources {
        sections.set_item(format!("source:{id}"), PyBytes::new(py, bytes))?;
    }
    for (id, bytes) in &opened.node_values {
        sections.set_item(format!("value:{id}"), PyBytes::new(py, bytes))?;
    }
    for node in &opened.nodes {
        if let NodeSource::Embedded { bytes } = &node.source {
            sections.set_item(format!("embedded:{}", node.id), PyBytes::new(py, bytes))?;
        }
    }
    Ok((status.to_string(), sections))
}

/// The digest scheme the graph of a study container names, or `None`. Reads nothing as trusted.
#[pyfunction]
fn study_graph_scheme(data: &[u8]) -> PyResult<Option<String>> {
    compiled_study::graph_digest_scheme(data).map_err(crate::value_err_display)
}

/// Wrap one per-family artifact as a study container with a single embedded node. Returns the
/// container bytes and the hex expectation of its retained invariant.
#[pyfunction]
fn wrap_family_artifact(
    kind: &str,
    identity: &str,
    artifact: &[u8],
) -> PyResult<(Vec<u8>, String)> {
    let written = compiled_study::wrap_family_artifact(kind, identity, artifact)
        .map_err(crate::value_err_display)?;
    Ok((written.bytes, written.expected_identity))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(write_compiled_study, m)?)?;
    m.add_function(wrap_pyfunction!(open_study_container, m)?)?;
    m.add_function(wrap_pyfunction!(wrap_family_artifact, m)?)?;
    m.add_function(wrap_pyfunction!(study_graph_scheme, m)?)?;
    m.add_function(wrap_pyfunction!(open_compiled_study, m)?)
}
