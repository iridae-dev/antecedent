//! The saved-study container around one per-family artifact.
//!
//! Every public `export` of a family returns a study container holding the family encoding as
//! one embedded node, and every public reader of exported bytes opens that container first.
//! The family encoder and decoder are unchanged: they see only the node payload.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_io::IoError;
use antecedent_io::compiled_study::{open_family_artifact, wrap_family_artifact};

/// Wrap `artifact`, the family encoding of kind `kind`, as a study container. The identity the
/// container binds is the content digest of the encoding, so equal encodings give equal bytes.
///
/// # Errors
/// An empty artifact or a container encoding failure, mapped by `refuse`.
pub(crate) fn seal<E>(
    kind: &str,
    artifact: &[u8],
    refuse: impl FnOnce(IoError) -> E,
) -> Result<Vec<u8>, E> {
    let identity = antecedent_core::blake3_hex(artifact);
    wrap_family_artifact(kind, &identity, artifact).map(|written| written.bytes).map_err(refuse)
}

/// The family encoding of kind `kind` held by the study container `bytes`.
///
/// # Errors
/// Bytes that are not a single-node study container of this kind (bare family bytes name the
/// retired format), mapped by `refuse`.
pub(crate) fn unseal<E>(
    bytes: &[u8],
    kind: &str,
    refuse: impl FnOnce(IoError) -> E,
) -> Result<Vec<u8>, E> {
    open_family_artifact(bytes, kind).map(|family| family.bytes).map_err(refuse)
}

/// [`seal`] for a caller whose error type converts from [`IoError`].
///
/// # Errors
/// As [`seal`].
pub(crate) fn seal_io(kind: &str, artifact: &[u8]) -> Result<Vec<u8>, IoError> {
    seal(kind, artifact, |error| error)
}

/// [`unseal`] for a caller whose error type converts from [`IoError`].
///
/// # Errors
/// As [`unseal`].
pub(crate) fn unseal_io(bytes: &[u8], kind: &str) -> Result<Vec<u8>, IoError> {
    unseal(bytes, kind, |error| error)
}
