//! The study container a per-family `export` returns: the family's own encoding is the payload of
//! one embedded node, and a per-family reader opens the container before it decodes.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::CanonicalWriter;
use antecedent_io::IoError;
use antecedent_io_core::RetainedArtifactIdentity;
use antecedent_io_core::compiled_study::{
    family_invariant, open_family_artifact, wrap_family_artifact,
};

const IDENTITY_DOMAIN: &str = "antecedent.family-artifact.identity";

/// Wrap one family encoding of `kind` as a study container. The identity the container declares
/// is the digest of the encoding.
pub(crate) fn wrap(kind: &str, payload: &[u8]) -> Result<Vec<u8>, IoError> {
    let identity = CanonicalWriter::digest_bytes_hex(IDENTITY_DOMAIN, payload);
    wrap_as(kind, &identity, payload)
}

/// Wrap one family encoding of `kind` as a study container that declares `identity`, the identity
/// the family itself names for the artifact.
pub(crate) fn wrap_as(kind: &str, identity: &str, payload: &[u8]) -> Result<Vec<u8>, IoError> {
    Ok(wrap_family_artifact(kind, identity, payload)?.bytes)
}

/// The family encoding of `kind` held by a study container.
pub(crate) fn unwrap(bytes: &[u8], kind: &str) -> Result<Vec<u8>, IoError> {
    Ok(open_family_artifact(bytes, kind)?.bytes)
}

/// [`unwrap`], admitting only the container whose retained invariant identity is `retained`.
pub(crate) fn unwrap_expecting(
    bytes: &[u8],
    kind: &str,
    retained: &RetainedArtifactIdentity,
) -> Result<Vec<u8>, IoError> {
    let artifact = open_family_artifact(bytes, kind)?;
    let invariant = family_invariant(&artifact.kind, &artifact.identity)?;
    antecedent_io_core::bind_retained_artifact(&invariant, retained)?;
    Ok(artifact.bytes)
}
