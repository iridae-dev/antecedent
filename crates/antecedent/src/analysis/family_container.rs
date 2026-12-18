//! Reading the saved-study container around one per-family artifact.
//!
//! Every public `export` of a family returns a study container written by
//! `antecedent_io_core::compiled_study::export_family_artifact`, which binds the family's own
//! sealed identity. Every public reader opens that container first and then reads the family
//! encoding, which is unchanged. Bare family bytes are refused.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_io::IoError;
use antecedent_io::compiled_study::open_family_artifact;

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

/// [`unseal`] for a caller whose error type converts from [`IoError`].
///
/// # Errors
/// As [`unseal`].
pub(crate) fn unseal_io(bytes: &[u8], kind: &str) -> Result<Vec<u8>, IoError> {
    unseal(bytes, kind, |error| error)
}

/// A container around an edited family encoding, for tests that tamper with one.
///
/// # Errors
/// A container encoding failure.
#[cfg(test)]
pub(crate) fn reseal(kind: &str, family: &[u8]) -> Result<Vec<u8>, IoError> {
    antecedent_io_core::compiled_study::export_family_artifact(kind, &[], family.to_vec())
}
