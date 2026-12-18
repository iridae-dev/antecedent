//! The byte admission every artifact reader shares.
//!
//! An artifact reader that has no execution context protects itself from untrusted bytes with
//! the format's default size ceiling. A reader that has a context uses the context's memory
//! limit instead, tighter or larger, and the default only when the context sets none. Writers
//! apply no fixed ceiling.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::ExecutionContext;
use antecedent_core::execution::AdmissionLease;

use crate::IoError;

/// The ceiling a reader applies to untrusted bytes when no memory limit is set: the largest of
/// the former per-format defaults. A memory limit replaces it, whether larger or smaller.
pub const DEFAULT_UNTRUSTED_ARTIFACT_BYTES: usize = 80 * 1024 * 1024;

/// Bytes charged per encoded byte for the parsed form of an artifact: a one-byte CBOR integer
/// becomes an eight-byte element (`f64` or `u64`), the worst expansion of a numeric array, so
/// the charge covers it. [`crate::convert::from_cbor`] leases the same factor.
pub const PARSED_FORM_FACTOR: u64 = 8;

/// An admission lease for artifact bytes, which also tells [`crate::convert::from_cbor`] on
/// this thread that the parsed form is already covered. Held for the decode; thread-bound.
#[derive(Debug)]
pub struct AdmittedArtifact {
    _lease: AdmissionLease,
    _cover: crate::convert::AdmittedParse,
}

/// The ceiling for a memory limit that may be absent: the limit itself when one is set (so a
/// small limit tightens the read and a large one raises it), otherwise
/// [`DEFAULT_UNTRUSTED_ARTIFACT_BYTES`]. Every untrusted-artifact reader derives its ceiling
/// here.
#[must_use]
pub fn artifact_byte_ceiling_for(memory_limit: Option<u64>) -> usize {
    memory_limit.map_or(DEFAULT_UNTRUSTED_ARTIFACT_BYTES, |limit| {
        // A limit above the address space cannot be exceeded by any in-memory artifact.
        usize::try_from(limit).unwrap_or(usize::MAX)
    })
}

/// The most artifact bytes `ctx` admits: its memory limit when set, otherwise
/// [`DEFAULT_UNTRUSTED_ARTIFACT_BYTES`].
///
/// A reader passes it where the format's default ceiling would otherwise go, so the artifact's
/// own over-size refusal reports it.
#[must_use]
pub fn artifact_byte_ceiling(ctx: &ExecutionContext) -> usize {
    artifact_byte_ceiling_for(ctx.memory_limit_bytes())
}

/// [`artifact_byte_ceiling`] for a caller with no context in hand: the active workflow's memory
/// limit, or [`DEFAULT_UNTRUSTED_ARTIFACT_BYTES`] when no workflow is active or it sets none.
/// Exporters and format sniffers use the same ceiling.
#[must_use]
pub fn artifact_byte_ceiling_ambient() -> usize {
    artifact_byte_ceiling_for(antecedent_core::numerical_admission::memory_limit_bytes())
}

/// Admit `len` artifact bytes (and their decoded form, estimated at [`PARSED_FORM_FACTOR`] times the
/// encoded size) against the context's memory limit, returning the lease that holds them.
///
/// For bytes in hand, [`admit_artifact`] reads the declared uncompressed size instead of
/// estimating it.
///
/// # Errors
/// [`IoError::Admission`] when the context cannot admit the bytes or is cancelled.
pub fn admit_artifact_bytes(ctx: &ExecutionContext, len: usize) -> Result<AdmissionLease, IoError> {
    let bytes = u64::try_from(len).unwrap_or(u64::MAX).saturating_mul(PARSED_FORM_FACTOR);
    ctx.acquire_admission(0, bytes).map_err(IoError::from)
}

/// The bytes a reader of the artifact `bytes` holds while it decodes: the encoded bytes plus the
/// uncompressed size the container's manifest declares, never less than [`PARSED_FORM_FACTOR`] times the
/// encoded size (the estimate for the parsed form).
///
/// A compressed section declares its decoded size in the manifest, so a small input that
/// declares a large payload is charged for the payload before any of it is decoded. Bytes that
/// are not a readable container, or that are longer than the ambient artifact ceiling, fall
/// back to the eight-times estimate without the manifest being parsed; the reader refuses them
/// itself.
#[must_use]
pub fn admission_bytes(bytes: &[u8]) -> u64 {
    charge_for(bytes, artifact_byte_ceiling_ambient())
}

/// [`admission_bytes`] under `ceiling`: bytes past it are not parsed, and a manifest past it is
/// refused unread.
fn charge_for(bytes: &[u8], ceiling: usize) -> u64 {
    let len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    let estimate = len.saturating_mul(PARSED_FORM_FACTOR);
    if bytes.len() > ceiling {
        return estimate;
    }
    let mut cursor = std::io::Cursor::new(bytes);
    let declared = crate::container::read_header_and_manifest_with(
        &mut cursor,
        &crate::container::ContainerLimits::for_declared_size_check(ceiling),
    )
    .ok()
    .and_then(|(manifest, _)| {
        manifest
            .sections
            .iter()
            .try_fold(0u64, |total, desc| total.checked_add(desc.uncompressed_size))
    });
    match declared {
        Some(declared) => estimate.max(len.saturating_add(declared)),
        None => estimate,
    }
}

/// Admit the artifact `bytes` against the context's memory limit, returning the lease that
/// holds the encoded bytes and the uncompressed size they declare (see [`admission_bytes`]).
///
/// The lease for the encoded length (times the parsed-form factor, which covers the manifest's parsed form) is
/// taken before the manifest is parsed, and the parse runs under it, so a context that cannot
/// hold the input refuses it before any manifest allocation. The charge is then raised to the
/// declared payload.
///
/// # Errors
/// [`IoError::Admission`] when the context cannot admit the bytes or is cancelled.
pub fn admit_artifact(ctx: &ExecutionContext, bytes: &[u8]) -> Result<AdmittedArtifact, IoError> {
    let len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    let floor = len.saturating_mul(PARSED_FORM_FACTOR);
    let holding = ctx.acquire_admission(0, floor).map_err(IoError::from)?;
    let charge = charge_for(bytes, artifact_byte_ceiling(ctx));
    if charge <= floor {
        return Ok(AdmittedArtifact {
            _lease: holding,
            _cover: crate::convert::AdmittedParse::begin(),
        });
    }
    // The declared payload exceeds the floor: replace the floor lease with one for the whole
    // charge, so the two are never held together.
    drop(holding);
    let lease = ctx.acquire_admission(0, charge).map_err(IoError::from)?;
    Ok(AdmittedArtifact { _lease: lease, _cover: crate::convert::AdmittedParse::begin() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_small_memory_limit_sets_the_ceiling_and_refuses_the_bytes() {
        let ctx = ExecutionContext::production_default(0).with_memory_limit(Some(1024));
        assert_eq!(artifact_byte_ceiling(&ctx), 1024);
        assert!(admit_artifact_bytes(&ctx, 16).is_ok());
        assert!(matches!(admit_artifact_bytes(&ctx, 4096), Err(IoError::Admission(_))));
    }

    #[test]
    fn outside_a_workflow_the_ambient_ceiling_is_the_untrusted_default_and_a_workflow_limit_replaces_it()
     {
        assert_eq!(artifact_byte_ceiling_ambient(), DEFAULT_UNTRUSTED_ARTIFACT_BYTES);
        let ctx = ExecutionContext::production_default(0).with_memory_limit(Some(1 << 30));
        let inside =
            antecedent_core::numerical_admission::with_context(&ctx, artifact_byte_ceiling_ambient);
        assert_eq!(inside, 1 << 30);
    }

    #[test]
    fn no_memory_limit_falls_back_to_the_untrusted_default() {
        let ctx = ExecutionContext::production_default(0);
        assert_eq!(artifact_byte_ceiling(&ctx), DEFAULT_UNTRUSTED_ARTIFACT_BYTES);
        assert_eq!(artifact_byte_ceiling_for(None), DEFAULT_UNTRUSTED_ARTIFACT_BYTES);
    }

    #[test]
    fn a_small_input_that_declares_a_large_payload_is_charged_for_the_payload() {
        use crate::container::{ArtifactManifest, CompressPolicy, EncodedArtifact, pack_section};
        use crate::wire::{ArtifactKind, FormatVersion, ProvenanceWire, SemanticVersion};
        // A highly compressible payload: tiny on the wire, a megabyte once decoded.
        let payload = vec![7u8; 1 << 20];
        let (descriptor, section) =
            pack_section("payload", "application/octet-stream", payload, CompressPolicy::Always);
        assert!(descriptor.compressed_size < 4096);
        let encoded = EncodedArtifact {
            manifest: ArtifactManifest {
                format_version: FormatVersion { major: 1, minor: 0 },
                minimum_reader_version: FormatVersion { major: 1, minor: 0 },
                artifact_kind: ArtifactKind::Other("admission-test".into()),
                library_version: SemanticVersion::from_crate_version(env!("CARGO_PKG_VERSION"))
                    .unwrap(),
                artifact_id: "admission-test".into(),
                sections: vec![descriptor],
                provenance: ProvenanceWire { note: "admission test".into() },
            },
            sections: vec![section],
        };
        let mut bytes = Vec::new();
        encoded.write_to(&mut bytes).unwrap();
        assert!(bytes.len() < 8192);
        // The eight-times estimate would lease under 64 KiB; the declared payload is a megabyte.
        assert!(admission_bytes(&bytes) >= (1 << 20));
        let ctx = ExecutionContext::production_default(0).with_memory_limit(Some(64 * 1024));
        assert!(matches!(admit_artifact(&ctx, &bytes), Err(IoError::Admission(_))));
        // The manifest of an input the context cannot hold is never parsed.
        let tiny = ExecutionContext::production_default(0).with_memory_limit(Some(16));
        assert!(matches!(admit_artifact(&tiny, &bytes), Err(IoError::Admission(_))));
        // Bytes past the ceiling are charged the estimate without parsing the manifest.
        assert_eq!(charge_for(&bytes, 8), u64::try_from(bytes.len()).unwrap() * PARSED_FORM_FACTOR);
        // Bytes that are no container fall back to the parsed-form estimate.
        assert_eq!(admission_bytes(&[0u8; 10]), 80);
    }
}
