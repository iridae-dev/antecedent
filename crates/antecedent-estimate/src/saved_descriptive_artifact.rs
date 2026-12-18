//! The saved-artifact machinery the descriptive families share.
//!
//! The descriptive comparison and the matched case-control analysis each keep one JSON body
//! (sorted keys, a `format` marker, a domain-separated digest of everything else) inside a
//! one-family study container. This module seals a body into that container and opens one
//! again: the container is read first, the family text is parsed under the artifact
//! ceiling, the `format` marker and the digest are checked, and the retained identity binds.
//! Each family then validates its own fields and replays its own computation.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::ExecutionContext;
use antecedent_io_core::IoError;
use antecedent_io_core::artifact_admission::admit_artifact_bytes;
use antecedent_io_core::canonical_json::canonical_json_value_digest;
use antecedent_io_core::compiled_study::{export_family_artifact, open_family_artifact};
use serde_json::{Map, Value};

use crate::error::EstimationError;

/// Why a saved descriptive artifact was refused.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum SavedDescriptiveError {
    /// The container is not the family's: bare family bytes (`compiled_study.retired_format`),
    /// another family's container, a damaged container, or one over the artifact ceiling.
    #[error(transparent)]
    Container(IoError),
    /// The body is not a well formed artifact of the family: not JSON, another `format`, a
    /// digest that does not match the content, an identity other than the retained one, or
    /// fields the format does not carry.
    #[error("{0}")]
    Malformed(String),
    /// The artifact would expand past the row budget the consumer allows.
    #[error("{0}")]
    Resource(String),
    /// The recomputation refused (a declaration or the kernel).
    #[error(transparent)]
    Replay(EstimationError),
    /// The stored result does not reproduce from the stored sufficient statistic.
    #[error("{0}")]
    ResultMismatch(String),
}

impl SavedDescriptiveError {
    pub(crate) fn malformed(why: impl Into<String>) -> Self {
        Self::Malformed(why.into())
    }
}

/// The sorted-key JSON body and its digest as the saved text.
pub(crate) fn seal_body(
    kind: &str,
    domain: &str,
    body: Value,
) -> Result<(Vec<u8>, String), SavedDescriptiveError> {
    let Value::Object(mut map) = body else {
        return Err(SavedDescriptiveError::malformed("the body is not an object"));
    };
    let digest = canonical_json_value_digest(domain, &Value::Object(map.clone()))
        .map_err(SavedDescriptiveError::Container)?;
    map.insert("digest".to_owned(), Value::String(digest.clone()));
    let text = serde_json::to_vec(&Value::Object(map))
        .map_err(|error| SavedDescriptiveError::malformed(error.to_string()))?;
    let container = export_family_artifact(kind, &[digest.as_str()], text)
        .map_err(SavedDescriptiveError::Container)?;
    Ok((container, digest))
}

/// Open the container, parse the family text under the artifact ceiling, and check the
/// `format` marker, the digest and the retained identity. Returns the body without its digest
/// and the digest.
pub(crate) fn open_body(
    bytes: &[u8],
    kind: &str,
    domain: &str,
    expected_identity: Option<&str>,
    ctx: &ExecutionContext,
) -> Result<(Map<String, Value>, String), SavedDescriptiveError> {
    let family = open_family_artifact(bytes, kind).map_err(SavedDescriptiveError::Container)?;
    let _lease =
        admit_artifact_bytes(ctx, family.bytes.len()).map_err(SavedDescriptiveError::Container)?;
    let Ok(Value::Object(mut body)) = serde_json::from_slice::<Value>(&family.bytes) else {
        return Err(SavedDescriptiveError::malformed("not valid JSON"));
    };
    if body.get("format").and_then(Value::as_str) != Some(kind) {
        return Err(SavedDescriptiveError::malformed(format!("format must be {kind:?}")));
    }
    let stored = body.remove("digest");
    let digest = canonical_json_value_digest(domain, &Value::Object(body.clone()))
        .map_err(SavedDescriptiveError::Container)?;
    if stored.as_ref().and_then(Value::as_str) != Some(digest.as_str()) {
        return Err(SavedDescriptiveError::malformed("digest does not match the content"));
    }
    if expected_identity.is_some_and(|expected| expected != digest) {
        return Err(SavedDescriptiveError::malformed(
            "identity differs from independently retained expected_identity",
        ));
    }
    Ok((body, digest))
}
