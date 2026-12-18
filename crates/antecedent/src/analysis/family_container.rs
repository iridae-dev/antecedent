//! The study container a per-family `export` returns: the family's own encoding is the payload of
//! one embedded node, and a per-family reader opens the container before it decodes.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::CanonicalWriter;
use antecedent_io::IoError;
use antecedent_io_core::compiled_study::{open_family_artifact, wrap_family_artifact};

const IDENTITY_DOMAIN: &str = "antecedent.family-artifact.identity";

/// Wrap one family encoding of `kind` as a study container. The identity the container declares
/// is the digest of the encoding.
pub(crate) fn wrap(kind: &str, payload: &[u8]) -> Result<Vec<u8>, IoError> {
    let identity = CanonicalWriter::digest_bytes_hex(IDENTITY_DOMAIN, payload);
    Ok(wrap_family_artifact(kind, &identity, payload)?.bytes)
}

/// The family encoding of `kind` held by a study container.
pub(crate) fn unwrap(bytes: &[u8], kind: &str) -> Result<Vec<u8>, IoError> {
    Ok(open_family_artifact(bytes, kind)?.bytes)
}
