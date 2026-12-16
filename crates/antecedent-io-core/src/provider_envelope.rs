//! Fixed native validation and artifact envelope for external Python providers.
//!
//! New results are written as a `provider_result_v1` artifact in the shared
//! sectioned container: a CBOR header section and the provider's opaque
//! artifact bytes, each under the container checksum. The original
//! `ANTEPROV2` frame stays readable, so results sealed by an earlier release
//! still open; nothing writes it any more.
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::convert::{from_cbor, to_cbor};

/// Frame magic of the pre-container envelope. Read-only.
const LEGACY_MAGIC: &[u8; 12] = b"ANTEPROV2\0\0\0";
const ARTIFACT_KIND: &str = crate::artifact_kinds::PROVIDER_RESULT;
const HEADER_SECTION: &str = "provider_result.header";
const ARTIFACT_SECTION: &str = "provider_result.artifact";
const MAX_HEADER: usize = 1 << 20;

/// Bounds on a provider envelope. The defaults (1 MiB header; the opaque artifact up to the ambient memory
/// limit, the active workflow's or the untrusted-bytes default outside one) apply to envelopes read without an
/// execution context; a caller with a context
/// builds the bounds with [`ProviderEnvelopeLimits::within`], which takes them from the
/// context's memory limit, and passes them to the `*_within` entry points or reads through the
/// `*_in` entry points. Exceeding a bound refuses the envelope.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProviderEnvelopeLimits {
    /// Largest encoded header, in bytes.
    pub max_header_bytes: usize,
    /// Largest opaque provider artifact, in bytes.
    pub max_artifact_bytes: usize,
}

impl Default for ProviderEnvelopeLimits {
    fn default() -> Self {
        Self {
            max_header_bytes: MAX_HEADER,
            max_artifact_bytes: crate::artifact_admission::artifact_byte_ceiling_ambient(),
        }
    }
}

impl ProviderEnvelopeLimits {
    /// The bounds an execution context admits: the header and the opaque artifact may each
    /// occupy up to the context's memory limit, or the untrusted-artifact default when it sets
    /// none.
    #[must_use]
    pub fn within(ctx: &antecedent_core::ExecutionContext) -> Self {
        let ceiling = crate::artifact_admission::artifact_byte_ceiling(ctx);
        Self { max_header_bytes: ceiling, max_artifact_bytes: ceiling }
    }

    /// Largest sealed result, container framing included.
    fn max_envelope_bytes(&self) -> usize {
        self.max_header_bytes.saturating_add(self.max_artifact_bytes).saturating_add(1 << 20)
    }
}

/// Host trust assigned to a separately installed provider result.
/// Native support is deliberately absent from this external envelope.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExternalProviderTrust {
    /// The provider or caller attests the result; the host has not verified it.
    ExternallyAttested,
    /// The host verified this exact request against independent fixtures.
    /// `verified_external` is the legacy spelling of the same status.
    #[serde(alias = "verified_external")]
    VerifiedExtension,
}

impl ExternalProviderTrust {
    fn as_str(self) -> &'static str {
        match self {
            Self::ExternallyAttested => "externally_attested",
            Self::VerifiedExtension => "verified_extension",
        }
    }
}

/// Versioned scientific and provenance claims attached to an external result.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderEnvelopeHeader {
    /// Envelope schema version, currently 1.
    pub version: u16,
    /// Explicitly registered host name for the provider.
    pub provider: String,
    /// Query family declared by the provider contract.
    pub query_family: String,
    /// Host trust boundary; native support cannot be encoded here.
    pub trust: ExternalProviderTrust,
    /// Digest of the provider's declarative contract.
    pub spec_digest: String,
    /// Digest of the exact request exercised by this result.
    pub request_digest: String,
    /// Host fixture evidence receipt, present only for verified results.
    pub verification_evidence_digest: Option<String>,
    /// Flattened row-major finite estimate.
    pub estimate: Vec<f64>,
    /// Estimate dimensions; an empty shape denotes a scalar.
    pub shape: Vec<usize>,
    /// Optional flattened finite uncertainty payload.
    pub uncertainty: Option<Vec<f64>>,
    /// Dimensions of the uncertainty payload, scalar or equal to `shape`.
    pub uncertainty_shape: Option<Vec<usize>>,
    /// Explicit semantics such as `point_only` or externally attested interval.
    pub uncertainty_semantics: String,
    /// Provider and caller assumptions retained in reported order.
    pub assumptions: Vec<String>,
    /// Provider reported support, separate from host trust.
    pub provider_support_status: String,
    /// Host and provider provenance. `trust_boundary` must match `trust`.
    pub provenance: BTreeMap<String, String>,
    /// BLAKE3 digest of the opaque external artifact, when present.
    pub external_artifact_digest: Option<String>,
}

impl ProviderEnvelopeHeader {
    /// The container's artifact id: a function of the registered provider, so
    /// a replayed result seals to the same bytes.
    #[must_use]
    pub fn artifact_id(&self) -> String {
        format!("provider-result:{}", self.provider)
    }
}

/// Native envelope plus opaque provider-specific artifact bytes.
#[derive(Clone, Debug, PartialEq)]
pub struct ProviderEnvelope {
    /// Validated versioned claims.
    pub header: ProviderEnvelopeHeader,
    /// Opaque receipt encoded by the provider's declared artifact codec.
    pub external_artifact: Option<Vec<u8>>,
}

fn digest64(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn nonempty(value: &str) -> bool {
    !value.trim().is_empty()
}

fn count(shape: &[usize]) -> Option<usize> {
    shape.iter().try_fold(1_usize, |product, dimension| product.checked_mul(*dimension))
}

fn validate(envelope: &ProviderEnvelope, limits: &ProviderEnvelopeLimits) -> Result<(), String> {
    let h = &envelope.header;
    if h.version != 1 {
        return Err("unsupported provider envelope version".into());
    }
    if !nonempty(&h.provider)
        || !nonempty(&h.query_family)
        || !nonempty(&h.uncertainty_semantics)
        || !nonempty(&h.provider_support_status)
        || h.assumptions.iter().any(|assumption| !nonempty(assumption))
    {
        return Err("provider envelope requires non-empty identity and claims".into());
    }
    if !digest64(&h.spec_digest) || !digest64(&h.request_digest) {
        return Err("provider spec and request digests must be 64 hex digits".into());
    }
    if h.trust == ExternalProviderTrust::VerifiedExtension {
        if !h.verification_evidence_digest.as_deref().is_some_and(digest64)
            || h.provenance.get("verification_evidence_digest")
                != h.verification_evidence_digest.as_ref()
        {
            return Err("verified extension requires matching host evidence digest".into());
        }
    } else if h.verification_evidence_digest.is_some()
        || h.provenance.contains_key("verification_evidence_digest")
    {
        return Err("externally attested result cannot carry verification evidence".into());
    }
    if h.provenance.get("registry_name") != Some(&h.provider)
        || h.provenance.get("trust_boundary").map(String::as_str) != Some(h.trust.as_str())
        || h.provenance.iter().any(|(key, value)| !nonempty(key) || !nonempty(value))
    {
        return Err("provider envelope provenance disagrees with host identity or trust".into());
    }
    if count(&h.shape) != Some(h.estimate.len())
        || h.estimate.iter().any(|value| !value.is_finite())
    {
        return Err("provider estimate shape or values are invalid".into());
    }
    match (&h.uncertainty, &h.uncertainty_shape) {
        (None, None) => {}
        (Some(values), Some(shape))
            if h.uncertainty_semantics != "point_only"
                && (shape.is_empty() || shape == &h.shape)
                && count(shape) == Some(values.len())
                && values.iter().all(|value| value.is_finite()) => {}
        _ => return Err("provider uncertainty shape or semantics are invalid".into()),
    }
    match (&envelope.external_artifact, &h.external_artifact_digest) {
        (None, None) => {}
        (Some(artifact), Some(digest))
            if artifact.len() <= limits.max_artifact_bytes
                && digest == &antecedent_core::blake3_hex(artifact) => {}
        _ => return Err("provider artifact digest or size is invalid".into()),
    }
    Ok(())
}

/// Validate and seal an external result through the shared container.
/// The opaque provider artifact is retained byte for byte.
pub fn seal_provider_envelope(envelope: ProviderEnvelope) -> Result<Vec<u8>, String> {
    // Writing what was computed never refuses on size: the artifact is admitted at its own
    // length and no header or container ceiling applies.
    let limits = ProviderEnvelopeLimits {
        max_header_bytes: 0,
        max_artifact_bytes: envelope.external_artifact.as_ref().map_or(0, Vec::len),
    };
    seal_envelope(envelope, &limits, false)
}

/// [`seal_provider_envelope`] under the caller's bounds.
pub fn seal_provider_envelope_within(
    envelope: ProviderEnvelope,
    limits: &ProviderEnvelopeLimits,
) -> Result<Vec<u8>, String> {
    seal_envelope(envelope, limits, true)
}

fn seal_envelope(
    mut envelope: ProviderEnvelope,
    limits: &ProviderEnvelopeLimits,
    enforce_ceilings: bool,
) -> Result<Vec<u8>, String> {
    envelope.header.external_artifact_digest =
        envelope.external_artifact.as_ref().map(|artifact| antecedent_core::blake3_hex(artifact));
    validate(&envelope, limits)?;
    let header = to_cbor(&envelope.header).map_err(|error| error.to_string())?;
    if enforce_ceilings && header.len() > limits.max_header_bytes {
        return Err("provider envelope header is too large".into());
    }
    let artifact = envelope.external_artifact.as_deref().unwrap_or(&[]);
    let artifact_id = envelope.header.artifact_id();
    crate::artifact_codec::encode_sectioned_io(
        &crate::ArtifactContainer {
            kind: ARTIFACT_KIND,
            note: "provider_result",
            max_bytes: enforce_ceilings.then(|| limits.max_envelope_bytes()),
            artifact_id: &artifact_id,
            library_version: env!("CARGO_PKG_VERSION"),
        },
        HEADER_SECTION,
        &envelope.header,
        &[crate::OutSection {
            id: ARTIFACT_SECTION,
            content_type: crate::CONTENT_BYTES,
            bytes: artifact,
        }],
        "unsupported provider result layout",
    )
    .map_err(|error| error.to_string())
}

/// Whether `bytes` are a provider result, in the container or the original frame.
#[must_use]
pub fn is_provider_envelope(bytes: &[u8]) -> bool {
    bytes.starts_with(LEGACY_MAGIC)
        || crate::container_kind(bytes).is_some_and(|kind| kind == ARTIFACT_KIND)
}

/// Check the checksum and decode an externally attested envelope.
/// A verified claim requires host-held evidence and must use
/// [`open_verified_provider_envelope`] instead.
///
/// The bounds are the ambient memory limit for bytes read without an execution context; a caller
/// with a context reads through [`open_provider_envelope_in`].
pub fn open_provider_envelope(bytes: &[u8]) -> Result<ProviderEnvelope, String> {
    open_provider_envelope_within(bytes, &ProviderEnvelopeLimits::default())
}

/// [`open_provider_envelope`] under the execution context: the bounds are the context's
/// memory limit, and the bytes are admitted against it for the decode.
pub fn open_provider_envelope_in(
    bytes: &[u8],
    ctx: &antecedent_core::ExecutionContext,
) -> Result<ProviderEnvelope, String> {
    let _lease =
        crate::artifact_admission::admit_artifact(ctx, bytes).map_err(|error| error.to_string())?;
    open_provider_envelope_within(bytes, &ProviderEnvelopeLimits::within(ctx))
}

/// [`open_provider_envelope_in`], admitting only the artifact the consumer retained: the bytes bind to
/// `retained` before they are read.
///
/// # Errors
/// As [`open_provider_envelope_in`], and `external_binding_mismatch` when the bytes are not the retained
/// artifact.
pub fn open_provider_envelope_expecting_in(
    bytes: &[u8],
    retained: &crate::retained_artifact::RetainedArtifactIdentity,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<ProviderEnvelope, String> {
    crate::retained_artifact::bind_retained_artifact(bytes, retained)
        .map_err(|error| error.to_string())?;
    open_provider_envelope_in(bytes, ctx)
}

/// [`inspect_provider_envelope`] under the execution context: the bounds are the context's
/// memory limit, and the bytes are admitted against it for the decode.
pub fn inspect_provider_envelope_in(
    bytes: &[u8],
    ctx: &antecedent_core::ExecutionContext,
) -> Result<ProviderEnvelope, String> {
    let _lease =
        crate::artifact_admission::admit_artifact(ctx, bytes).map_err(|error| error.to_string())?;
    inspect_provider_envelope_within(bytes, &ProviderEnvelopeLimits::within(ctx))
}

/// As [`open_provider_envelope`], admitting only the artifact the consumer retained.
///
/// The bytes bind to `retained`
/// ([`crate::retained_artifact::bind_retained_artifact`]) before they are read.
///
/// # Errors
///
/// As [`open_provider_envelope`], and `external_binding_mismatch` when the bytes are not the
/// retained artifact.
pub fn open_provider_envelope_expecting(
    bytes: &[u8],
    retained: &crate::retained_artifact::RetainedArtifactIdentity,
) -> Result<ProviderEnvelope, String> {
    crate::retained_artifact::bind_retained_artifact(bytes, retained)
        .map_err(|error| error.to_string())?;
    open_provider_envelope(bytes)
}

/// [`open_provider_envelope`] under the caller's bounds.
pub fn open_provider_envelope_within(
    bytes: &[u8],
    limits: &ProviderEnvelopeLimits,
) -> Result<ProviderEnvelope, String> {
    decode_provider_envelope(bytes, Expectation::Attested, limits)
}

/// As [`open_provider_envelope_within`], admitting only the artifact the consumer retained.
///
/// The bytes bind to `retained`
/// ([`crate::retained_artifact::bind_retained_artifact`]) before they are read.
///
/// # Errors
///
/// As [`open_provider_envelope_within`], and `external_binding_mismatch` when the bytes are not the
/// retained artifact.
pub fn open_provider_envelope_within_expecting(
    bytes: &[u8],
    limits: &ProviderEnvelopeLimits,
    retained: &crate::retained_artifact::RetainedArtifactIdentity,
) -> Result<ProviderEnvelope, String> {
    crate::retained_artifact::bind_retained_artifact(bytes, retained)
        .map_err(|error| error.to_string())?;
    open_provider_envelope_within(bytes, limits)
}

/// Decode a verified result only when its spec, request, and evidence digests
/// match the host registry's independently held verification receipt.
pub fn open_verified_provider_envelope(
    bytes: &[u8],
    expected_spec_digest: &str,
    expected_request_digest: &str,
    expected_evidence_digest: &str,
) -> Result<ProviderEnvelope, String> {
    decode_provider_envelope(
        bytes,
        Expectation::Verified(
            expected_spec_digest,
            expected_request_digest,
            expected_evidence_digest,
        ),
        &ProviderEnvelopeLimits::default(),
    )
}

/// As [`open_verified_provider_envelope`], admitting only the artifact the consumer retained.
///
/// The bytes bind to `retained`
/// ([`crate::retained_artifact::bind_retained_artifact`]) before they are read.
///
/// # Errors
///
/// As [`open_verified_provider_envelope`], and `external_binding_mismatch` when the bytes are not the
/// retained artifact.
pub fn open_verified_provider_envelope_expecting(
    bytes: &[u8],
    expected_spec_digest: &str,
    expected_request_digest: &str,
    expected_evidence_digest: &str,
    retained: &crate::retained_artifact::RetainedArtifactIdentity,
) -> Result<ProviderEnvelope, String> {
    crate::retained_artifact::bind_retained_artifact(bytes, retained)
        .map_err(|error| error.to_string())?;
    open_verified_provider_envelope(
        bytes,
        expected_spec_digest,
        expected_request_digest,
        expected_evidence_digest,
    )
}

/// [`open_verified_provider_envelope`] under the execution context: the bounds are the context's
/// memory limit, and the bytes are admitted against it for the decode.
///
/// # Errors
/// As [`open_verified_provider_envelope`]; bytes the context cannot admit are refused.
pub fn open_verified_provider_envelope_in(
    bytes: &[u8],
    expected_spec_digest: &str,
    expected_request_digest: &str,
    expected_evidence_digest: &str,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<ProviderEnvelope, String> {
    let _lease =
        crate::artifact_admission::admit_artifact(ctx, bytes).map_err(|error| error.to_string())?;
    decode_provider_envelope(
        bytes,
        Expectation::Verified(
            expected_spec_digest,
            expected_request_digest,
            expected_evidence_digest,
        ),
        &ProviderEnvelopeLimits::within(ctx),
    )
}

/// [`open_verified_provider_envelope_in`], admitting only the artifact the consumer retained: the
/// bytes bind to `retained` before they are read.
///
/// # Errors
/// As [`open_verified_provider_envelope_in`], and `external_binding_mismatch` when the bytes are
/// not the retained artifact.
pub fn open_verified_provider_envelope_expecting_in(
    bytes: &[u8],
    expected_spec_digest: &str,
    expected_request_digest: &str,
    expected_evidence_digest: &str,
    retained: &crate::retained_artifact::RetainedArtifactIdentity,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<ProviderEnvelope, String> {
    crate::retained_artifact::bind_retained_artifact(bytes, retained)
        .map_err(|error| error.to_string())?;
    open_verified_provider_envelope_in(
        bytes,
        expected_spec_digest,
        expected_request_digest,
        expected_evidence_digest,
        ctx,
    )
}

/// Decode and structurally validate an envelope without crediting its trust.
///
/// For generic readers: the header's `trust` is what the producer *declared*.
/// A `verified_extension` claim is believed only through
/// [`open_verified_provider_envelope`] against host-held evidence.
pub fn inspect_provider_envelope(bytes: &[u8]) -> Result<ProviderEnvelope, String> {
    inspect_provider_envelope_within(bytes, &ProviderEnvelopeLimits::default())
}

/// [`inspect_provider_envelope`] under the caller's bounds.
pub fn inspect_provider_envelope_within(
    bytes: &[u8],
    limits: &ProviderEnvelopeLimits,
) -> Result<ProviderEnvelope, String> {
    decode_provider_envelope(bytes, Expectation::Declared, limits)
}

#[derive(Clone, Copy)]
enum Expectation<'a> {
    /// Only an externally attested envelope opens.
    Attested,
    /// A verified envelope opens only under these spec, request and evidence digests.
    Verified(&'a str, &'a str, &'a str),
    /// Structural decoding only; trust stays a declaration.
    Declared,
}

fn decode_provider_envelope(
    bytes: &[u8],
    expectation: Expectation<'_>,
    limits: &ProviderEnvelopeLimits,
) -> Result<ProviderEnvelope, String> {
    let (header, external_artifact) = if bytes.starts_with(LEGACY_MAGIC) {
        decode_legacy_frame(bytes, limits)?
    } else {
        decode_container_frame(bytes, limits)?
    };
    match (header.trust, expectation) {
        (_, Expectation::Declared)
        | (ExternalProviderTrust::ExternallyAttested, Expectation::Attested) => {}
        (
            ExternalProviderTrust::VerifiedExtension,
            Expectation::Verified(spec, request, evidence),
        ) if header.spec_digest == spec
            && header.request_digest == request
            && header.verification_evidence_digest.as_deref() == Some(evidence) => {}
        _ => return Err("provider envelope trust requires matching host verification".into()),
    }
    let envelope = ProviderEnvelope { header, external_artifact };
    validate(&envelope, limits)?;
    Ok(envelope)
}

fn decode_container_frame(
    bytes: &[u8],
    limits: &ProviderEnvelopeLimits,
) -> Result<(ProviderEnvelopeHeader, Option<Vec<u8>>), String> {
    let (header, [artifact]) = crate::artifact_codec::decode_sectioned_io_raw(
        ARTIFACT_KIND,
        limits.max_envelope_bytes(),
        HEADER_SECTION,
        &[ARTIFACT_SECTION],
        "unsupported provider result layout",
        bytes,
    )
    .map_err(|error| error.to_string())?;
    if header.len() > limits.max_header_bytes || artifact.len() > limits.max_artifact_bytes {
        return Err("provider envelope section lengths are invalid".into());
    }
    let header: ProviderEnvelopeHeader = from_cbor(&header).map_err(|error| error.to_string())?;
    if header.external_artifact_digest.is_none() && !artifact.is_empty() {
        return Err("provider envelope carries an unclaimed artifact section".into());
    }
    let artifact = header.external_artifact_digest.is_some().then_some(artifact);
    Ok((header, artifact))
}

/// The `ANTEPROV2` frame: magic, header and artifact lengths, JSON header,
/// artifact, trailing BLAKE3 of everything before it.
fn decode_legacy_frame(
    bytes: &[u8],
    limits: &ProviderEnvelopeLimits,
) -> Result<(ProviderEnvelopeHeader, Option<Vec<u8>>), String> {
    let prefix = LEGACY_MAGIC.len() + 8;
    if bytes.len() < prefix + 32 {
        return Err("provider envelope magic or length is invalid".into());
    }
    let header_len = u32::from_le_bytes(
        bytes[LEGACY_MAGIC.len()..LEGACY_MAGIC.len() + 4]
            .try_into()
            .map_err(|_| "provider header length is invalid")?,
    ) as usize;
    let artifact_len = u32::from_le_bytes(
        bytes[LEGACY_MAGIC.len() + 4..prefix]
            .try_into()
            .map_err(|_| "provider artifact length is invalid")?,
    ) as usize;
    if header_len > limits.max_header_bytes
        || artifact_len > limits.max_artifact_bytes
        || bytes.len() != prefix + header_len + artifact_len + 32
    {
        return Err("provider envelope section lengths are invalid".into());
    }
    let signed = &bytes[..bytes.len() - 32];
    if blake3::hash(signed).as_bytes() != &bytes[bytes.len() - 32..] {
        return Err("provider envelope checksum mismatch".into());
    }
    let header: ProviderEnvelopeHeader =
        serde_json::from_slice(&bytes[prefix..prefix + header_len])
            .map_err(|error| error.to_string())?;
    if header.external_artifact_digest.is_none() && artifact_len != 0 {
        return Err("provider envelope carries an unclaimed artifact section".into());
    }
    let artifact = header
        .external_artifact_digest
        .is_some()
        .then(|| bytes[prefix + header_len..prefix + header_len + artifact_len].to_vec());
    Ok((header, artifact))
}

#[cfg(test)]
mod memory_limit_tests {
    use super::*;

    #[test]
    fn a_small_memory_limit_refuses_an_oversized_envelope() {
        let ctx =
            antecedent_core::ExecutionContext::production_default(0).with_memory_limit(Some(1024));
        assert!(open_provider_envelope_in(&[0_u8; 4096], &ctx).is_err());
        assert!(inspect_provider_envelope_in(&[0_u8; 4096], &ctx).is_err());
        assert_eq!(ProviderEnvelopeLimits::within(&ctx).max_artifact_bytes, 1024);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> ProviderEnvelope {
        ProviderEnvelope {
            header: ProviderEnvelopeHeader {
                version: 1,
                provider: "external-econml".into(),
                query_family: "effect".into(),
                trust: ExternalProviderTrust::ExternallyAttested,
                spec_digest: "a".repeat(64),
                request_digest: "b".repeat(64),
                verification_evidence_digest: None,
                estimate: vec![2.0],
                shape: vec![],
                uncertainty: None,
                uncertainty_shape: None,
                uncertainty_semantics: "point_only".into(),
                assumptions: vec!["backdoor adjustment".into()],
                provider_support_status: "caller_asserted".into(),
                provenance: BTreeMap::from([
                    ("registry_name".into(), "external-econml".into()),
                    ("trust_boundary".into(), "externally_attested".into()),
                    ("adapter".into(), "EconMLProviderAdapter".into()),
                ]),
                external_artifact_digest: None,
            },
            external_artifact: Some(b"original-econml-receipt".to_vec()),
        }
    }

    /// The pre-container frame, kept only to prove old bytes still open.
    fn legacy_frame(envelope: &ProviderEnvelope) -> Vec<u8> {
        let mut header = envelope.header.clone();
        header.external_artifact_digest =
            envelope.external_artifact.as_ref().map(|a| antecedent_core::blake3_hex(a));
        let header = serde_json::to_vec(&header).unwrap();
        let artifact = envelope.external_artifact.as_deref().unwrap_or(&[]);
        let mut bytes = LEGACY_MAGIC.to_vec();
        bytes.extend_from_slice(&u32::try_from(header.len()).unwrap().to_le_bytes());
        bytes.extend_from_slice(&u32::try_from(artifact.len()).unwrap().to_le_bytes());
        bytes.extend_from_slice(&header);
        bytes.extend_from_slice(artifact);
        let checksum = blake3::hash(&bytes);
        bytes.extend_from_slice(checksum.as_bytes());
        bytes
    }

    #[test]
    fn econml_receipt_round_trips_without_reencoding() {
        let bytes = seal_provider_envelope(fixture()).unwrap();
        assert!(is_provider_envelope(&bytes));
        assert!(bytes.starts_with(b"CAUSAL\0\0"), "new results use the shared container");
        let decoded = open_provider_envelope(&bytes).unwrap();
        assert_eq!(decoded.external_artifact.as_deref(), Some(&b"original-econml-receipt"[..]));
        assert_eq!(decoded.header.estimate, [2.0]);
        assert_eq!(seal_provider_envelope(decoded).unwrap(), bytes);
    }

    #[test]
    fn a_container_checksum_shape_trust_and_point_only_refusals() {
        let mut bytes = seal_provider_envelope(fixture()).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 1;
        assert!(open_provider_envelope(&bytes).is_err());
        let mut bad = fixture();
        bad.header.shape = vec![2];
        assert!(seal_provider_envelope(bad).unwrap_err().contains("shape"));
        let mut bad = fixture();
        bad.header.trust = ExternalProviderTrust::VerifiedExtension;
        assert!(seal_provider_envelope(bad).unwrap_err().contains("evidence"));
        let mut bad = fixture();
        bad.header.uncertainty = Some(vec![0.1]);
        bad.header.uncertainty_shape = Some(vec![]);
        assert!(seal_provider_envelope(bad).unwrap_err().contains("uncertainty"));
    }

    #[test]
    fn an_original_frame_still_opens_and_reseals_into_the_container() {
        let original = fixture();
        let old = legacy_frame(&original);
        assert!(is_provider_envelope(&old));
        let decoded = open_provider_envelope(&old).unwrap();
        assert_eq!(decoded.external_artifact, original.external_artifact);
        assert_eq!(decoded.header.estimate, [2.0]);
        let mut tampered = old.clone();
        tampered[LEGACY_MAGIC.len() + 8] ^= 1;
        assert!(open_provider_envelope(&tampered).unwrap_err().contains("checksum"));
        let sealed = seal_provider_envelope(decoded).unwrap();
        assert_eq!(open_provider_envelope(&sealed).unwrap(), original_with_digest(original));
    }

    fn original_with_digest(mut envelope: ProviderEnvelope) -> ProviderEnvelope {
        envelope.header.external_artifact_digest =
            envelope.external_artifact.as_ref().map(|a| antecedent_core::blake3_hex(a));
        envelope
    }

    #[test]
    fn inspection_decodes_a_verified_claim_without_crediting_it() {
        let evidence = "c".repeat(64);
        let mut verified = fixture();
        verified.header.trust = ExternalProviderTrust::VerifiedExtension;
        verified.header.verification_evidence_digest = Some(evidence.clone());
        verified.header.provenance.insert("trust_boundary".into(), "verified_extension".into());
        verified.header.provenance.insert("verification_evidence_digest".into(), evidence.clone());
        let bytes = seal_provider_envelope(verified).unwrap();
        assert!(open_provider_envelope(&bytes).is_err());
        let inspected = inspect_provider_envelope(&bytes).unwrap();
        assert_eq!(inspected.header.trust, ExternalProviderTrust::VerifiedExtension);
        // The declared label is credited only against the host's own evidence.
        assert!(
            open_verified_provider_envelope(
                &bytes,
                &"a".repeat(64),
                &"b".repeat(64),
                &"d".repeat(64)
            )
            .is_err()
        );
        assert!(
            open_verified_provider_envelope(&bytes, &"e".repeat(64), &"b".repeat(64), &evidence)
                .is_err()
        );
        let opened =
            open_verified_provider_envelope(&bytes, &"a".repeat(64), &"b".repeat(64), &evidence)
                .unwrap();
        assert_eq!(opened, inspected);
        let limits = ProviderEnvelopeLimits::default();
        let declared = decode_provider_envelope(&bytes, Expectation::Declared, &limits).unwrap();
        assert_eq!(declared.header.trust, ExternalProviderTrust::VerifiedExtension);
        assert_ne!(declared.header.trust, ExternalProviderTrust::ExternallyAttested);
        let attested = seal_provider_envelope(fixture()).unwrap();
        assert!(
            decode_provider_envelope(
                &attested,
                Expectation::Verified(&"a".repeat(64), &"b".repeat(64), &evidence),
                &limits,
            )
            .is_err(),
            "an attested envelope is not opened as verified"
        );
        let matched = decode_provider_envelope(
            &bytes,
            Expectation::Verified(&"a".repeat(64), &"b".repeat(64), &evidence),
            &limits,
        )
        .unwrap();
        assert_eq!(matched.header.trust, ExternalProviderTrust::VerifiedExtension);
        assert!(
            decode_provider_envelope(
                &bytes,
                Expectation::Verified(&"a".repeat(64), &"b".repeat(64), &"d".repeat(64)),
                &limits,
            )
            .is_err()
        );
    }

    #[test]
    fn decode_provider_envelope_keeps_declared_trust_and_refuses_a_mismatch() {
        let limits = ProviderEnvelopeLimits::default();
        let attested = seal_provider_envelope(fixture()).unwrap();
        let decoded = decode_provider_envelope(&attested, Expectation::Declared, &limits).unwrap();
        assert_eq!(decoded.header.trust, ExternalProviderTrust::ExternallyAttested);
        let spec = "a".repeat(64);
        let request = "b".repeat(64);
        let evidence = "c".repeat(64);
        assert!(
            decode_provider_envelope(
                &attested,
                Expectation::Verified(&spec, &request, &evidence),
                &limits,
            )
            .is_err(),
            "an attested envelope is not a verified provider"
        );

        let mut verified = fixture();
        verified.header.trust = ExternalProviderTrust::VerifiedExtension;
        verified.header.verification_evidence_digest = Some(evidence.clone());
        verified.header.provenance.insert("trust_boundary".into(), "verified_extension".into());
        verified.header.provenance.insert("verification_evidence_digest".into(), evidence.clone());
        let bytes = seal_provider_envelope(verified).unwrap();
        assert!(
            decode_provider_envelope(
                &bytes,
                Expectation::Verified(&spec, &request, &"d".repeat(64)),
                &limits,
            )
            .is_err()
        );
        let matched = decode_provider_envelope(
            &bytes,
            Expectation::Verified(&spec, &request, &evidence),
            &limits,
        )
        .unwrap();
        assert_eq!(matched.header.trust, ExternalProviderTrust::VerifiedExtension);
        let inspected = decode_provider_envelope(&bytes, Expectation::Declared, &limits).unwrap();
        assert_eq!(inspected.header.trust, ExternalProviderTrust::VerifiedExtension);
        assert_ne!(inspected.header.trust, ExternalProviderTrust::ExternallyAttested);
    }

    #[test]
    fn provider_restoration_requires_the_entire_host_verification_binding() {
        let limits = ProviderEnvelopeLimits::default();
        let evidence = "c".repeat(64);
        for verified in [false, true] {
            let mut envelope = fixture();
            if verified {
                envelope.header.trust = ExternalProviderTrust::VerifiedExtension;
                envelope.header.verification_evidence_digest = Some(evidence.clone());
                envelope
                    .header
                    .provenance
                    .insert("trust_boundary".into(), "verified_extension".into());
                envelope
                    .header
                    .provenance
                    .insert("verification_evidence_digest".into(), evidence.clone());
            }
            let bytes = seal_provider_envelope(envelope).unwrap();
            for mask in 0u8..8 {
                let spec = if mask & 1 != 0 { "d" } else { "a" }.repeat(64);
                let request = if mask & 2 != 0 { "d" } else { "b" }.repeat(64);
                let proof = if mask & 4 != 0 { "d" } else { "c" }.repeat(64);
                for mode in 0..3 {
                    let expectation = match mode {
                        0 => Expectation::Declared,
                        1 => Expectation::Attested,
                        _ => Expectation::Verified(&spec, &request, &proof),
                    };
                    let result = decode_provider_envelope(&bytes, expectation, &limits);
                    let admitted = mode == 0
                        || (mode == 1 && !verified)
                        || (mode == 2 && verified && mask == 0);
                    assert_eq!(
                        result.is_ok(),
                        admitted,
                        "provider_restore_binding: verified={verified} mask={mask} mode={mode}"
                    );
                    if !admitted {
                        assert_eq!(
                            result.as_ref().err().map(String::as_str),
                            Some("provider envelope trust requires matching host verification")
                        );
                    }
                    if let Ok(restored) = result {
                        assert_eq!(
                            restored.header.trust,
                            if verified {
                                ExternalProviderTrust::VerifiedExtension
                            } else {
                                ExternalProviderTrust::ExternallyAttested
                            }
                        );
                        assert_eq!(restored.header.spec_digest, "a".repeat(64));
                        assert_eq!(restored.header.request_digest, "b".repeat(64));
                        assert_eq!(
                            restored.header.verification_evidence_digest.as_deref(),
                            verified.then_some(evidence.as_str())
                        );
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod retained_tests {
    use super::*;
    use crate::retained_artifact::{RETAINED_ARTIFACT_REFUSAL, RetainedArtifactIdentity};

    #[test]
    fn verified_expecting_in_refuses_other_bytes_and_a_small_memory_limit() {
        let bytes: &[u8] = b"not an artifact";
        let other = RetainedArtifactIdentity::of_bytes(b"another artifact");
        let ctx = antecedent_core::ExecutionContext::production_default(0);
        let (a, b, c) = ("a".repeat(64), "b".repeat(64), "c".repeat(64));
        let refused = format!(
            "{:?}",
            open_verified_provider_envelope_expecting_in(bytes, &a, &b, &c, &other, &ctx).err()
        );
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
        let matching = RetainedArtifactIdentity::of_bytes(bytes);
        let reached =
            open_verified_provider_envelope_expecting_in(bytes, &a, &b, &c, &matching, &ctx)
                .expect_err("not an envelope");
        assert!(!reached.contains(RETAINED_ARTIFACT_REFUSAL), "{reached}");
        let small =
            antecedent_core::ExecutionContext::production_default(0).with_memory_limit(Some(1024));
        assert!(open_verified_provider_envelope_in(&[0_u8; 4096], &a, &b, &c, &small).is_err());
    }

    #[test]
    fn provider_envelope_expecting_binds_the_retained_bytes() {
        let bytes: &[u8] = b"not an artifact";
        let retained = RetainedArtifactIdentity::of_bytes(bytes);
        let other = RetainedArtifactIdentity::of_bytes(b"another artifact");
        // open_provider_envelope_expecting
        assert_eq!(
            format!("{:?}", open_provider_envelope_expecting(bytes, &retained).err()),
            format!("{:?}", open_provider_envelope(bytes).err()),
        );
        let refused = format!("{:?}", open_provider_envelope_expecting(bytes, &other).err());
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
        // open_provider_envelope_within_expecting
        assert_eq!(
            format!(
                "{:?}",
                open_provider_envelope_within_expecting(
                    bytes,
                    &ProviderEnvelopeLimits::default(),
                    &retained
                )
                .err()
            ),
            format!(
                "{:?}",
                open_provider_envelope_within(bytes, &ProviderEnvelopeLimits::default()).err()
            ),
        );
        let refused = format!(
            "{:?}",
            open_provider_envelope_within_expecting(
                bytes,
                &ProviderEnvelopeLimits::default(),
                &other
            )
            .err()
        );
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
        // open_verified_provider_envelope_expecting
        assert_eq!(
            format!(
                "{:?}",
                open_verified_provider_envelope_expecting(bytes, "", "", "", &retained).err()
            ),
            format!("{:?}", open_verified_provider_envelope(bytes, "", "", "").err()),
        );
        let refused = format!(
            "{:?}",
            open_verified_provider_envelope_expecting(bytes, "", "", "", &other).err()
        );
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
    }

    #[test]
    fn provider_envelope_expecting_binds_the_retained_bytes_with_a_context_refuses_other_bytes() {
        let bytes: &[u8] = b"not an artifact";
        let _retained = RetainedArtifactIdentity::of_bytes(bytes);
        let other = RetainedArtifactIdentity::of_bytes(b"another artifact");
        let ctx = antecedent_core::ExecutionContext::production_default(0);
        let refused = open_provider_envelope_expecting_in(bytes, &other, &ctx)
            .err()
            .map(|error| format!("{error:?}"));
        let refused = refused.expect("other bytes are refused");
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
    }
}
