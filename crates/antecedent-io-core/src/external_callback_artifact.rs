//! Portable attested callback output; closures and provider authority are never serialized.
//!
//! New output is an `external_callback_v1` artifact in the shared sectioned
//! container: a CBOR section of execution identities and the original claim
//! artifact as an opaque section. The earlier `ANTCALLBACK1` frame stays
//! readable; nothing writes it any more.
// SPDX-License-Identifier: MIT OR Apache-2.0
use crate::IoError;
use crate::external_claim_artifact::{ExternalClaimArtifact, ExternalClaimIdentity};
use serde::{Deserialize, Serialize};

/// Frame magic of the pre-container artifact. Read-only.
const LEGACY_MAGIC: &[u8] = b"ANTCALLBACK1";
const ARTIFACT_KIND: &str = crate::artifact_kinds::EXTERNAL_CALLBACK;
const META_SECTION: &str = "external_callback.meta";
const CLAIM_SECTION: &str = "external_callback.claim";
const META_VERSION: u16 = 1;
/// Default ceiling on the bytes of an execution envelope read without an execution context. A
/// caller with a context reads through [`ExternalCallbackArtifact::consume_in`] or
/// [`ExternalCallbackArtifact::inspect_in`], where the context's memory limit is the ceiling.
#[deprecated(
    since = "3.1.0",
    note = "the default readers are bounded by the ambient memory limit; removed in 4.0"
)]
pub const MAX_CALLBACK_ARTIFACT_BYTES: usize = 6 * 1024 * 1024;
/// An independently checked original external claim plus declared execution identities.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExternalCallbackArtifact {
    /// Full actual callback input identity, including raw payload and RNG.
    pub request_digest: [u8; 32],
    /// Exact descriptor, including provider version, environment and replay policy.
    pub provider_digest: [u8; 32],
    /// Declared replay policy, not a purity proof.
    pub policy: String,
    /// Original external claim's independent expected identity.
    pub identity: ExternalClaimIdentity,
    /// Original external claim artifact, carrying finite values and external trust.
    pub artifact: Vec<u8>,
}

/// The CBOR section: everything but the opaque claim bytes.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CallbackMeta {
    version: u16,
    request_digest: [u8; 32],
    provider_digest: [u8; 32],
    policy: String,
    identity: ExternalClaimIdentity,
}

impl ExternalCallbackArtifact {
    /// The container's artifact id, a function of the provider.
    #[must_use]
    pub fn artifact_id(&self) -> String {
        format!("external-callback:{}", self.identity.provider_id)
    }

    /// Whether `bytes` are a callback artifact, in the container or the original frame.
    #[must_use]
    pub fn recognizes(bytes: &[u8]) -> bool {
        bytes.starts_with(LEGACY_MAGIC)
            || crate::compiled_study::open_family_artifact(bytes, FAMILY_KIND).is_ok()
    }

    /// Encode a validated original claim and execution envelope.
    /// # Errors
    /// Invalid original claim or non-attested trust; the byte size has no fixed ceiling.
    pub fn export(&self) -> Result<Vec<u8>, IoError> {
        // The claim bytes are already resident; validating them applies no further ceiling.
        self.validate(self.artifact.len())?;
        let artifact_id = self.artifact_id();
        let bytes = crate::artifact_codec::encode_sectioned_io(
            &crate::ArtifactContainer {
                kind: ARTIFACT_KIND,
                note: "external_callback",
                max_bytes: None,
                artifact_id: &artifact_id,
                library_version: env!("CARGO_PKG_VERSION"),
            },
            META_SECTION,
            &CallbackMeta {
                version: META_VERSION,
                request_digest: self.request_digest,
                provider_digest: self.provider_digest,
                policy: self.policy.clone(),
                identity: self.identity.clone(),
            },
            &[crate::OutSection {
                id: CLAIM_SECTION,
                content_type: crate::CONTENT_BYTES,
                bytes: &self.artifact,
            }],
            "unsupported external callback layout",
        )?;
        crate::compiled_study::export_family_artifact(FAMILY_KIND, &[&self.artifact_id()], &bytes)
    }

    /// Decode and independently validate the existing scientific claim.
    /// This checks declarations and bytes; it confers no provider numerical verification.
    /// # Errors
    /// Bounds, format, or original external claim refusal.
    ///
    /// The byte ceiling is the ambient memory limit (the active workflow's, or the untrusted-bytes default outside one), the default for bytes read
    /// without a context; a caller with an execution context reads through [`Self::consume_in`],
    /// which raises the ceiling to the context's memory limit.
    pub fn consume(bytes: &[u8], request: &[u8; 32], provider: &[u8; 32]) -> Result<Self, IoError> {
        Self::consume_within(
            bytes,
            request,
            provider,
            crate::artifact_admission::artifact_byte_ceiling_ambient(),
        )
    }

    /// [`Self::consume`] under the execution context: the context's memory limit is the byte
    /// ceiling, and the bytes are admitted against it for the decode.
    /// # Errors
    /// As [`Self::consume`], and an admission refusal when the context cannot admit the bytes.
    pub fn consume_in(
        bytes: &[u8],
        request: &[u8; 32],
        provider: &[u8; 32],
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Self, IoError> {
        let _lease = crate::artifact_admission::admit_artifact(ctx, bytes)?;
        Self::consume_within(
            bytes,
            request,
            provider,
            crate::artifact_admission::artifact_byte_ceiling(ctx),
        )
    }

    /// [`Self::consume_in`], admitting only the artifact the consumer retained: the bytes bind to
    /// `retained` before they are read.
    ///
    /// # Errors
    /// As [`Self::consume_in`], and `external_binding_mismatch` when the bytes are not the retained
    /// artifact.
    pub fn consume_expecting_in(
        bytes: &[u8],
        request: &[u8; 32],
        provider: &[u8; 32],
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Self, IoError> {
        crate::compiled_study::load_family_expecting(bytes, retained, |bytes| {
            Self::consume_in(bytes, request, provider, ctx)
        })
    }

    /// As [`Self::consume`], admitting only the artifact the consumer retained.
    ///
    /// The bytes bind to `retained`
    /// ([`crate::retained_artifact::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::consume`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn consume_expecting(
        bytes: &[u8],
        request: &[u8; 32],
        provider: &[u8; 32],
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
    ) -> Result<Self, IoError> {
        crate::compiled_study::load_family_expecting(bytes, retained, |bytes| {
            Self::consume(bytes, request, provider)
        })
    }

    /// [`Self::consume`] under the caller's byte bound instead of the default ceiling.
    /// # Errors
    /// As [`Self::consume`]; an envelope over `max_bytes` is refused.
    pub fn consume_within(
        bytes: &[u8],
        request: &[u8; 32],
        provider: &[u8; 32],
        max_bytes: usize,
    ) -> Result<Self, IoError> {
        let value = Self::inspect_within(bytes, max_bytes)?;
        if &value.request_digest != request || &value.provider_digest != provider {
            return Err(IoError::Convert("callback artifact execution identity mismatch".into()));
        }
        Ok(value)
    }

    /// As [`Self::consume_within`], admitting only the artifact the consumer retained.
    ///
    /// The bytes bind to `retained`
    /// ([`crate::retained_artifact::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::consume_within`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn consume_within_expecting(
        bytes: &[u8],
        request: &[u8; 32],
        provider: &[u8; 32],
        max_bytes: usize,
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
    ) -> Result<Self, IoError> {
        crate::compiled_study::load_family_expecting(bytes, retained, |bytes| {
            Self::consume_within(bytes, request, provider, max_bytes)
        })
    }

    /// Decode and validate without matching execution identities: the claim and
    /// its declared identity must agree, but nothing says which request it answers.
    /// # Errors
    /// Bounds, format, or original external claim refusal.
    pub fn inspect(bytes: &[u8]) -> Result<Self, IoError> {
        Self::inspect_bounded(
            bytes,
            crate::artifact_admission::artifact_byte_ceiling_ambient(),
            crate::artifact_admission::artifact_byte_ceiling_ambient(),
        )
    }

    /// [`Self::inspect`] under the execution context: the context's memory limit is the byte
    /// ceiling of the envelope and of the claim, and the bytes are admitted against it.
    /// # Errors
    /// As [`Self::inspect`], and an admission refusal when the context cannot admit the bytes.
    pub fn inspect_in(
        bytes: &[u8],
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Self, IoError> {
        let _lease = crate::artifact_admission::admit_artifact(ctx, bytes)?;
        Self::inspect_within(bytes, crate::artifact_admission::artifact_byte_ceiling(ctx))
    }

    /// [`Self::inspect`] under the caller's byte bound instead of the default ceiling.
    /// # Errors
    /// As [`Self::inspect`]; an envelope over `max_bytes` is refused.
    pub fn inspect_within(bytes: &[u8], max_bytes: usize) -> Result<Self, IoError> {
        Self::inspect_bounded(bytes, max_bytes, max_bytes)
    }

    fn inspect_bounded(
        bytes: &[u8],
        max_bytes: usize,
        claim_max_bytes: usize,
    ) -> Result<Self, IoError> {
        if bytes.len() > max_bytes {
            return Err(IoError::Convert("invalid callback artifact envelope".into()));
        }
        let family = crate::compiled_study::open_family_artifact(bytes, FAMILY_KIND)?;
        let bytes = family.bytes.as_slice();
        let value = if bytes.starts_with(LEGACY_MAGIC) {
            Self::decode_legacy(bytes)?
        } else {
            Self::decode_container(bytes, max_bytes)?
        };
        value.validate(claim_max_bytes)?;
        Ok(value)
    }

    fn decode_container(bytes: &[u8], max_bytes: usize) -> Result<Self, IoError> {
        // The version is read from the untyped value and gated before the typed
        // shape is interpreted, so a newer body is `UnsupportedVersion`, not a
        // shape error.
        let (meta, [artifact]): (CallbackMeta, _) =
            crate::artifact_codec::decode_sectioned_io_versioned(
                ARTIFACT_KIND,
                max_bytes,
                META_SECTION,
                &[CLAIM_SECTION],
                "invalid callback artifact envelope",
                META_VERSION,
                bytes,
            )?;
        Ok(Self {
            request_digest: meta.request_digest,
            provider_digest: meta.provider_digest,
            policy: meta.policy,
            identity: meta.identity,
            artifact,
        })
    }

    /// The `ANTCALLBACK1` magic is the legacy frame's version: it carries no
    /// version word, its fields are closed (`deny_unknown_fields`) and its size
    /// is bounded by the envelope cap checked in [`Self::inspect`].
    fn decode_legacy(bytes: &[u8]) -> Result<Self, IoError> {
        let mut remaining = &bytes[LEGACY_MAGIC.len()..];
        let value: Self = ciborium::from_reader(&mut remaining)
            .map_err(|error| IoError::Convert(error.to_string()))?;
        if !remaining.is_empty() {
            return Err(IoError::Convert("callback artifact execution identity mismatch".into()));
        }
        Ok(value)
    }

    fn validate(&self, claim_max_bytes: usize) -> Result<(), IoError> {
        if !matches!(
            self.policy.as_str(),
            "deterministic" | "seeded" | "stateful" | "side_effecting"
        ) || self.identity.trust
            != crate::external_claim_artifact::ExternalClaimTrust::ExternallyAttested
        {
            return Err(IoError::Convert("callback output has unsupported replay or trust".into()));
        }
        ExternalClaimArtifact::from_bytes_within(&self.artifact, &self.identity, claim_max_bytes)?;
        Ok(())
    }
}

/// Kind of the study-container node that holds the encoding.
const FAMILY_KIND: &str = "external_callback";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unrelated_bytes_are_not_recognized_or_decoded() {
        assert!(!ExternalCallbackArtifact::recognizes(b"not an artifact"));
        assert!(ExternalCallbackArtifact::recognizes(b"ANTCALLBACK1\x00"));
        assert!(ExternalCallbackArtifact::inspect(b"not an artifact").is_err());
        assert!(ExternalCallbackArtifact::inspect(b"ANTCALLBACK1\xff").is_err());
    }

    #[test]
    fn a_caller_byte_bound_refuses_an_envelope_over_it() {
        // Over a one-byte bound the envelope is refused before any decoding.
        assert!(ExternalCallbackArtifact::inspect_within(b"ANTCALLBACK1\x00", 1).is_err());
        assert!(
            ExternalCallbackArtifact::consume_within(b"ANTCALLBACK1\x00", &[0; 32], &[0; 32], 1)
                .is_err()
        );
    }
}

#[cfg(test)]
mod retained_tests {
    use super::*;
    use crate::retained_artifact::{RETAINED_ARTIFACT_REFUSAL, RetainedArtifactIdentity};

    #[test]
    fn external_callback_artifact_expecting_binds_the_retained_bytes() {
        let (fixture, retained) = crate::compiled_study::retained_fixture();
        let bytes: &[u8] = &fixture;

        let other = RetainedArtifactIdentity::of_bytes(b"another artifact");
        // ExternalCallbackArtifact::consume_expecting
        assert_eq!(
            format!(
                "{:?}",
                ExternalCallbackArtifact::consume_expecting(bytes, &[0; 32], &[0; 32], &retained)
                    .err()
            ),
            format!("{:?}", ExternalCallbackArtifact::consume(bytes, &[0; 32], &[0; 32]).err()),
        );
        let refused = format!(
            "{:?}",
            ExternalCallbackArtifact::consume_expecting(bytes, &[0; 32], &[0; 32], &other).err()
        );
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
        // ExternalCallbackArtifact::consume_within_expecting
        assert_eq!(
            format!(
                "{:?}",
                ExternalCallbackArtifact::consume_within_expecting(
                    bytes,
                    &[0; 32],
                    &[0; 32],
                    1 << 20,
                    &retained
                )
                .err()
            ),
            format!(
                "{:?}",
                ExternalCallbackArtifact::consume_within(bytes, &[0; 32], &[0; 32], 1 << 20).err()
            ),
        );
        let refused = format!(
            "{:?}",
            ExternalCallbackArtifact::consume_within_expecting(
                bytes,
                &[0; 32],
                &[0; 32],
                1 << 20,
                &other
            )
            .err()
        );
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
    }

    #[test]
    fn external_callback_artifact_expecting_binds_the_retained_bytes_with_a_context_refuses_other_bytes()
     {
        let (fixture, _retained) = crate::compiled_study::retained_fixture();
        let bytes: &[u8] = &fixture;

        let other = RetainedArtifactIdentity::of_bytes(b"another artifact");
        let ctx = antecedent_core::ExecutionContext::production_default(0);
        let refused =
            ExternalCallbackArtifact::consume_expecting_in(bytes, &[0; 32], &[0; 32], &other, &ctx)
                .err()
                .map(|error| format!("{error:?}"));
        let refused = refused.expect("other bytes are refused");
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
    }
}
