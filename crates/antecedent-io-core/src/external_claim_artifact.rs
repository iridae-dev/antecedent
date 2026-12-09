//! Portable artifact for a finite external response grid bound to a checked contract.
//!
//! The artifact states that the numbers were computed by a foreign provider,
//! names that execution, and carries the premises the binding stage checked.
//! A consumer supplies its own expected identity on load; a resealed change in
//! any scientific, provider, trust or premise field is refused. The artifact
//! never claims native estimation and grants no interval or calibration.

use antecedent_contract::{
    BoundExternalClaim, BoundTrustLevel, CompositionLink, CompositionStage,
    ExternalUncertaintyMeaning, ProvenanceChain, ProvenanceChainError, ScientificQuantity,
};
use serde::{Deserialize, Serialize};

use crate::error::IoError;
use crate::quantity_wire::{DistributionMeaningWire, ScientificQuantityWire};

/// Default ceiling on the artifact bytes accepted before decode allocation when no execution
/// context is in hand. A caller with a context reads through
/// [`ExternalClaimArtifact::from_bytes_in`], where the context's memory limit is the ceiling.
pub const MAX_EXTERNAL_CLAIM_ARTIFACT_BYTES: usize = 4 * 1024 * 1024;
/// Maximum number of response coordinates.
pub const MAX_EXTERNAL_CLAIM_COORDINATES: usize = 100_000;
/// Maximum entries in each evidence, assumption, equivalence, lineage and verification list.
pub const MAX_EXTERNAL_CLAIM_LIST_ITEMS: usize = 1024;
/// Maximum declared provider capabilities.
pub const MAX_EXTERNAL_CLAIM_CAPABILITIES: usize = 64;
/// Metadata version of external claim artifacts. Version 2 computes the provider
/// fingerprint over explicit coordinate fields and counted lists, and requires
/// sorted, distinct capabilities.
pub const EXTERNAL_CLAIM_METADATA_VERSION: u16 = 2;
const ARTIFACT_KIND: &str = crate::artifact_kinds::EXTERNAL_RESPONSE_CLAIM;
const META_SECTION: &str = "external_claim.meta";
const VALUES_SECTION: &str = "external_claim.values";
const LABELS: [&str; 5] =
    ["supported", "weak_overlap", "extrapolative", "outside_empirical_support", "missing_evidence"];

/// Trust label preserved without upgrading it during load.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExternalClaimTrust {
    /// Supplier assertion only.
    ExternallyAttested,
    /// The exact provider contract passed object-level verification. Written as
    /// `verified_extension`, the shared Rust/Python provider-trust vocabulary.
    #[serde(rename = "verified_extension", alias = "verified_external")]
    ExactRequestVerified,
}

impl From<BoundTrustLevel> for ExternalClaimTrust {
    fn from(level: BoundTrustLevel) -> Self {
        match level {
            BoundTrustLevel::ExternallyAttested => Self::ExternallyAttested,
            BoundTrustLevel::ExactRequestVerified => Self::ExactRequestVerified,
        }
    }
}

/// Everything a consumer must independently agree on before reading numbers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExternalClaimIdentity {
    /// Independently checked causal-contract identity.
    pub causal_contract_id: String,
    /// Graph identity shared by contract and provider.
    pub graph_id: String,
    /// Structural identification status name.
    pub identification: String,
    /// Response coordinates in exact value order.
    pub quantities: Vec<ScientificQuantityWire>,
    /// Provider service identity.
    pub provider_id: String,
    /// Provider object identity.
    pub object_id: String,
    /// Provider version.
    pub version_id: String,
    /// Provider input or model snapshot.
    pub snapshot_id: String,
    /// Exact request fingerprint.
    pub request_id: String,
    /// BLAKE3 digest of the ordered little-endian f64 value payload, retained
    /// independently by the consumer alongside the scientific identity.
    pub values_blake3: String,
    /// Trust held by the provider object.
    pub trust: ExternalClaimTrust,
    /// Support label per coordinate (`SupportStatus` names); `missing_evidence`
    /// where the provider declared none.
    pub point_status: Vec<String>,
    /// Provider-declared uncertainty method; absent means no uncertainty claim.
    pub uncertainty_method: Option<String>,
    /// Evidence factors used.
    pub evidence_ids: Vec<String>,
    /// Assumptions relied on.
    pub assumption_ids: Vec<String>,
    /// Checked equivalences support an observational law.
    pub equivalence_ids: Vec<String>,
    /// Derivation chain behind the values, parents before children.
    pub lineage: Vec<LineageLinkWire>,
    /// What one value of the provider's law means (`DistributionMeaning` wire name).
    pub provider_meaning: String,
    /// Operations the provider object declared at this request, sorted.
    pub capabilities: Vec<String>,
    /// BLAKE3 of the complete provider contract (identity, meaning, sorted
    /// capabilities, ordered coordinates); a different request or capability
    /// set has a different fingerprint.
    pub provider_fingerprint: String,
    /// Passed verification probes; present exactly when trust is
    /// `verified_extension`, and covering only `provider_fingerprint`.
    pub verification: Option<Vec<VerificationProbeWire>>,
}

/// One passed verification probe on the wire.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VerificationProbeWire {
    /// Property name (`normalization`, `moments`, ...).
    pub kind: String,
    /// Provider value.
    pub observed: f64,
    /// Independent expected value.
    pub expected: f64,
    /// Predeclared absolute tolerance.
    pub tolerance: f64,
}

/// One derivation step on the wire.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LineageLinkWire {
    /// Stable link identity.
    pub id: String,
    /// `CompositionStage` wire name.
    pub stage: String,
    /// Identities of earlier links this one was derived from.
    pub parents: Vec<String>,
    /// Merkle digest of this link (BLAKE3 over its id, stage and parent digests).
    pub digest: String,
    /// The digests of `parents`, in the same order, as this link believes them.
    pub parent_digests: Vec<String>,
}

fn chain_error(error: &ProvenanceChainError) -> IoError {
    let refusal = error.to_refusal();
    IoError::Refused {
        code: refusal.code,
        message: format!(
            "{}: lineage is not a valid digest-linked derivation chain",
            refusal.detail
        ),
    }
}

/// Build the wire lineage, with every Merkle digest, from `(id, stage, parents)`
/// triples listed in dependency order. A consumer writes its expected identity
/// from constants through this and gets the same digests the producer records.
///
/// # Errors
/// An unknown stage or an invalid chain refuses.
pub fn lineage_wire(links: &[(&str, &str, &[&str])]) -> Result<Vec<LineageLinkWire>, IoError> {
    let composed = links
        .iter()
        .map(|(id, stage, parents)| {
            Ok(CompositionLink {
                id: (*id).to_owned(),
                stage: CompositionStage::from_name(stage)
                    .ok_or_else(|| IoError::Convert(format!("unknown lineage stage `{stage}`")))?,
                parents: parents.iter().map(|p| (*p).to_owned()).collect(),
                declared_parent_digests: None,
            })
        })
        .collect::<Result<Vec<_>, IoError>>()?;
    wire_from_chain(&ProvenanceChain::new(composed).map_err(|e| chain_error(&e))?)
}

/// Wire form of every link in a validated chain.
///
/// # Errors
/// Never in practice; digests exist for every link of a validated chain.
pub fn wire_from_chain(chain: &ProvenanceChain) -> Result<Vec<LineageLinkWire>, IoError> {
    chain
        .links()
        .iter()
        .map(|link| {
            let digest_of =
                |id: &str| chain.digest_of(id).map(str::to_owned).map_err(|e| chain_error(&e));
            Ok(LineageLinkWire {
                id: link.id.clone(),
                stage: link.stage.as_str().to_owned(),
                parents: link.parents.clone(),
                digest: digest_of(&link.id)?,
                parent_digests: link
                    .parents
                    .iter()
                    .map(|parent| digest_of(parent))
                    .collect::<Result<Vec<_>, IoError>>()?,
            })
        })
        .collect()
}

impl ExternalClaimIdentity {
    /// The derivation chain, rebuilt and validated from the wire. Every link's
    /// declared parent digests and its own recorded digest are recomputed and
    /// compared, so a changed id, stage or parent anywhere upstream refuses.
    ///
    /// # Errors
    /// An unknown stage, unresolved parent, duplicate link or digest mismatch
    /// refuses.
    pub fn provenance_chain(&self) -> Result<ProvenanceChain, IoError> {
        let links = self
            .lineage
            .iter()
            .map(|link| {
                Ok(CompositionLink {
                    id: link.id.clone(),
                    stage: CompositionStage::from_name(&link.stage).ok_or_else(|| {
                        IoError::Convert(format!("unknown lineage stage `{}`", link.stage))
                    })?,
                    parents: link.parents.clone(),
                    declared_parent_digests: Some(link.parent_digests.clone()),
                })
            })
            .collect::<Result<Vec<_>, IoError>>()?;
        let chain = ProvenanceChain::new(links).map_err(|e| chain_error(&e))?;
        for link in &self.lineage {
            chain.verify_digest(&link.id, &link.digest).map_err(|e| chain_error(&e))?;
        }
        Ok(chain)
    }

    /// Identity of a bound claim under a named causal contract.
    ///
    /// # Errors
    /// Blank contract IDs, non-response claims and invalid coordinates refuse.
    pub fn from_claim(
        claim: &BoundExternalClaim,
        causal_contract_id: &str,
    ) -> Result<Self, IoError> {
        let Some(values) = claim.values() else {
            return Err(IoError::Convert("claim is not a finite response grid".into()));
        };
        Self::from_claim_with_digest(claim, causal_contract_id, values_digest(values))
    }

    /// Identity of a bound claim whose values digest is `values_blake3`: the
    /// ordered values of a grid, or the column a column claim is bound to.
    pub(crate) fn from_claim_with_digest(
        claim: &BoundExternalClaim,
        causal_contract_id: &str,
        values_blake3: String,
    ) -> Result<Self, IoError> {
        let execution = claim.execution();
        let value = Self {
            causal_contract_id: causal_contract_id.into(),
            graph_id: claim.graph_id().into(),
            identification: claim.identification().as_str().into(),
            quantities: claim.quantities().iter().map(ScientificQuantityWire::from).collect(),
            provider_id: execution.provider_id.clone(),
            object_id: execution.object_id.clone(),
            version_id: execution.version_id.clone(),
            snapshot_id: execution.snapshot_id.clone(),
            request_id: execution.request_id.clone(),
            values_blake3,
            trust: claim.trust().into(),
            point_status: claim
                .point_status()
                .unwrap_or_default()
                .iter()
                .map(|status| status.as_str().to_owned())
                .collect(),
            uncertainty_method: match claim.uncertainty() {
                ExternalUncertaintyMeaning::None => None,
                ExternalUncertaintyMeaning::ProviderDeclared { method_id } => {
                    Some(method_id.clone())
                }
            },
            evidence_ids: claim.evidence_ids().to_vec(),
            assumption_ids: claim.assumption_ids().to_vec(),
            equivalence_ids: claim.equivalence_ids().to_vec(),
            lineage: wire_from_chain(
                &claim.provenance_chain(causal_contract_id).map_err(|error| chain_error(&error))?,
            )?,
            provider_meaning: claim
                .provider_meaning()
                .map(|meaning| {
                    serde_json::to_value(DistributionMeaningWire::from(meaning))
                        .ok()
                        .and_then(|v| v.as_str().map(str::to_owned))
                        .ok_or_else(|| IoError::Convert("unnamed provider meaning".into()))
                })
                .transpose()?
                .ok_or_else(|| IoError::Convert("claim has no provider law meaning".into()))?,
            capabilities: {
                let mut names: Vec<String> = claim
                    .capabilities()
                    .iter()
                    .map(|c| antecedent_contract::capability_name(*c).to_owned())
                    .collect();
                names.sort();
                names.dedup();
                names
            },
            provider_fingerprint: String::new(),
            verification: match claim.trust() {
                BoundTrustLevel::ExactRequestVerified => Some(
                    claim
                        .verification()
                        .iter()
                        .map(|p| VerificationProbeWire {
                            kind: antecedent_contract::probe_name(p.kind).to_owned(),
                            observed: p.observed,
                            expected: p.expected,
                            tolerance: p.tolerance,
                        })
                        .collect(),
                ),
                BoundTrustLevel::ExternallyAttested => None,
            },
        };
        let value = Self { provider_fingerprint: value.compute_fingerprint(), ..value };
        value.validate()?;
        Ok(value)
    }

    /// Recompute the complete provider-contract fingerprint from this identity.
    /// A consumer builds its expected identity from constants and sets this itself.
    #[must_use]
    pub fn compute_fingerprint(&self) -> String {
        let mut hasher =
            antecedent_core::CanonicalWriter::new("antecedent.external_claim.provider_fingerprint");
        hasher
            .text(&self.provider_id)
            .text(&self.object_id)
            .text(&self.version_id)
            .text(&self.snapshot_id)
            .text(&self.request_id)
            .text(&self.provider_meaning);
        let mut capabilities = self.capabilities.clone();
        capabilities.sort();
        hasher.texts(&capabilities);
        hasher.word(self.quantities.len() as u64);
        for quantity in &self.quantities {
            hasher
                .word(u64::from(quantity.version))
                .text(&quantity.variable_id)
                .text(&quantity.variable_name)
                .text(&quantity.role)
                .text(&quantity.units)
                .text(&quantity.population_id)
                .text(&quantity.regime_id)
                .word(u64::from(quantity.horizon))
                .text(&quantity.functional_id)
                .word(quantity.conditioning.len() as u64);
            for condition in &quantity.conditioning {
                hasher.text(&condition.variable_id).text(&condition.value_id);
            }
            hasher.text(&quantity.transform_id);
        }
        hasher.finish_hex()
    }

    pub(crate) fn validate(&self) -> Result<(), IoError> {
        if self.quantities.is_empty() || self.quantities.len() > MAX_EXTERNAL_CLAIM_COORDINATES {
            return Err(IoError::TooLarge);
        }
        if [
            self.evidence_ids.len(),
            self.assumption_ids.len(),
            self.equivalence_ids.len(),
            self.lineage.len(),
            self.verification.as_ref().map_or(0, Vec::len),
        ]
        .into_iter()
        .any(|count| count > MAX_EXTERNAL_CLAIM_LIST_ITEMS)
            || self.capabilities.len() > MAX_EXTERNAL_CLAIM_CAPABILITIES
            || self.lineage.iter().any(|link| {
                link.parents.len() > MAX_EXTERNAL_CLAIM_LIST_ITEMS
                    || link.parent_digests.len() > MAX_EXTERNAL_CLAIM_LIST_ITEMS
            })
        {
            return Err(IoError::TooLarge);
        }
        if self.capabilities.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(IoError::Convert(
                "external claim capabilities must be sorted and distinct".into(),
            ));
        }
        for quantity in &self.quantities {
            ScientificQuantity::try_from(quantity.clone())
                .map_err(|error| IoError::Convert(error.into()))?;
        }
        if self.point_status.len() != self.quantities.len()
            || self.point_status.iter().any(|label| !LABELS.contains(&label.as_str()))
        {
            return Err(IoError::Convert("invalid external claim support labels".into()));
        }
        if self.values_blake3.len() != 64
            || !self.values_blake3.bytes().all(|byte| byte.is_ascii_hexdigit())
        {
            return Err(IoError::Convert("invalid external claim value digest".into()));
        }
        if [
            &self.causal_contract_id,
            &self.graph_id,
            &self.identification,
            &self.provider_id,
            &self.object_id,
            &self.version_id,
            &self.snapshot_id,
            &self.request_id,
        ]
        .into_iter()
        .any(|id| id.trim().is_empty())
        {
            return Err(IoError::Convert("missing external claim identity".into()));
        }
        if self.provider_fingerprint != self.compute_fingerprint() {
            return Err(IoError::Convert("provider fingerprint differs from its contract".into()));
        }
        match (&self.verification, self.trust) {
            (None, ExternalClaimTrust::ExternallyAttested) => {}
            (Some(probes), ExternalClaimTrust::ExactRequestVerified) => {
                let passed = !probes.is_empty()
                    && probes.iter().all(|p| {
                        antecedent_contract::probe_from_name(&p.kind).is_some()
                            && p.observed.is_finite()
                            && p.expected.is_finite()
                            && p.tolerance.is_finite()
                            && p.tolerance >= 0.0
                            && (p.observed - p.expected).abs() <= p.tolerance
                    });
                if !passed {
                    return Err(IoError::Convert(
                        "verification receipt has a failed or unknown probe".into(),
                    ));
                }
            }
            _ => {
                return Err(IoError::Convert(
                    "verification receipt must accompany exactly verified trust".into(),
                ));
            }
        }
        self.provenance_chain()?
            .require_stages(
                BoundExternalClaim::CLAIM_LINK_ID,
                &[
                    CompositionStage::CausalContract,
                    CompositionStage::ExternalProvider,
                    CompositionStage::Claim,
                ],
            )
            .map_err(|error| IoError::Convert(format!("incomplete lineage: {error:?}")))?;
        Ok(())
    }
}

/// Stored metadata; values are a separate f64 LE section.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExternalClaimMetadata {
    /// Metadata format version.
    pub version: u16,
    /// Complete scientific, provider and premise identity.
    pub identity: ExternalClaimIdentity,
    /// Always false: the numbers were computed outside Antecedent.
    pub native_estimation: bool,
}

/// A validated finite response grid plus its bound identity.
#[derive(Clone, Debug, PartialEq)]
pub struct ExternalClaimArtifact {
    metadata: ExternalClaimMetadata,
    values: Vec<f64>,
}

fn validate(meta: &ExternalClaimMetadata, values: &[f64]) -> Result<(), IoError> {
    if meta.version != EXTERNAL_CLAIM_METADATA_VERSION {
        return Err(IoError::UnsupportedVersion { version: u32::from(meta.version) });
    }
    if meta.native_estimation {
        return Err(IoError::Convert("external claim cannot be native estimation".into()));
    }
    meta.identity.validate()?;
    if values.len() != meta.identity.quantities.len() || values.iter().any(|v| !v.is_finite()) {
        return Err(IoError::Convert("invalid external claim values or length".into()));
    }
    if values_digest(values) != meta.identity.values_blake3 {
        return Err(IoError::Convert("external claim values differ from retained identity".into()));
    }
    Ok(())
}

/// The digest of a claim's response values, as carried in
/// [`ExternalClaimIdentity::values_blake3`]: the length and every value's bit pattern
/// under the shared canonical writer, so a changed value is a changed identity.
#[must_use]
pub fn values_digest(values: &[f64]) -> String {
    antecedent_contract::external_values_digest(values)
}

impl ExternalClaimArtifact {
    /// Own the bound claim's values under its identity.
    ///
    /// # Errors
    /// Non-response claims, blank IDs and invalid coordinates refuse.
    pub fn from_bound_claim(
        claim: &BoundExternalClaim,
        causal_contract_id: &str,
    ) -> Result<Self, IoError> {
        let values = claim
            .values()
            .ok_or_else(|| IoError::Convert("claim is not a finite response grid".into()))?
            .to_vec();
        let metadata = ExternalClaimMetadata {
            version: EXTERNAL_CLAIM_METADATA_VERSION,
            identity: ExternalClaimIdentity::from_claim(claim, causal_contract_id)?,
            native_estimation: false,
        };
        validate(&metadata, &values)?;
        Ok(Self { metadata, values })
    }

    /// Validate and own metadata and values.
    ///
    /// # Errors
    /// Shape, finiteness, identity and the non-native flag are checked.
    pub fn new(metadata: ExternalClaimMetadata, values: Vec<f64>) -> Result<Self, IoError> {
        validate(&metadata, &values)?;
        Ok(Self { metadata, values })
    }

    /// Bound metadata.
    #[must_use]
    pub fn metadata(&self) -> &ExternalClaimMetadata {
        &self.metadata
    }

    /// Response values in coordinate order.
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Name of the external execution that produced the numbers.
    #[must_use]
    pub fn provenance_label(&self) -> String {
        let id = &self.metadata.identity;
        format!("external:{}/{}@{}#{}", id.provider_id, id.object_id, id.version_id, id.snapshot_id)
    }

    /// Serialize through the checksummed sectioned container.
    ///
    /// # Errors
    /// Invalid content refuses; the byte size has no fixed ceiling.
    pub fn to_bytes(&self, artifact_id: &str) -> Result<Vec<u8>, IoError> {
        validate(&self.metadata, &self.values)?;
        let mut value_bytes = Vec::with_capacity(self.values.len() * 8);
        for value in &self.values {
            value_bytes.extend_from_slice(&value.to_le_bytes());
        }
        crate::artifact_codec::encode_sectioned_io(
            &crate::ArtifactContainer {
                kind: ARTIFACT_KIND,
                note: "external_response_claim",
                max_bytes: None,
                artifact_id,
                library_version: env!("CARGO_PKG_VERSION"),
            },
            META_SECTION,
            &self.metadata,
            &[crate::OutSection {
                id: VALUES_SECTION,
                content_type: crate::CONTENT_BYTES,
                bytes: &value_bytes,
            }],
            "unsupported external claim layout",
        )
    }

    /// Load and check against an independently retained identity.
    ///
    /// # Errors
    /// Oversized, truncated, corrupt, incompatible or semantically changed
    /// artifacts refuse before any value is exposed.
    ///
    /// The byte ceiling is the ambient memory limit (the active workflow's, or the untrusted-bytes default outside one), the default for bytes
    /// read without a context; a caller with an execution context reads through
    /// [`Self::from_bytes_in`], which raises the ceiling to the context's memory limit.
    pub fn from_bytes(bytes: &[u8], expected: &ExternalClaimIdentity) -> Result<Self, IoError> {
        Self::from_bytes_within(
            bytes,
            expected,
            crate::artifact_admission::artifact_byte_ceiling_ambient(),
        )
    }

    /// [`Self::from_bytes`] under the execution context: the context's memory limit is the byte
    /// ceiling, and the bytes are admitted against it for the decode.
    ///
    /// # Errors
    /// As [`Self::from_bytes`], and an admission refusal when the context cannot admit the bytes.
    pub fn from_bytes_in(
        bytes: &[u8],
        expected: &ExternalClaimIdentity,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Self, IoError> {
        let _lease = crate::artifact_admission::admit_artifact(ctx, bytes)?;
        Self::from_bytes_within(
            bytes,
            expected,
            crate::artifact_admission::artifact_byte_ceiling(ctx),
        )
    }

    /// [`Self::from_bytes_in`], admitting only the artifact the consumer retained: the bytes bind to
    /// `retained` before they are read.
    ///
    /// # Errors
    /// As [`Self::from_bytes_in`], and `external_binding_mismatch` when the bytes are not the retained
    /// artifact.
    pub fn from_bytes_expecting_in(
        bytes: &[u8],
        expected: &ExternalClaimIdentity,
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Self, IoError> {
        crate::retained_artifact::load_expecting(bytes, retained, |bytes| {
            Self::from_bytes_in(bytes, expected, ctx)
        })
    }

    /// As [`Self::from_bytes`], admitting only the artifact the consumer retained.
    ///
    /// The bytes bind to `retained`
    /// ([`crate::retained_artifact::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::from_bytes`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn from_bytes_expecting(
        bytes: &[u8],
        expected: &ExternalClaimIdentity,
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
    ) -> Result<Self, IoError> {
        crate::retained_artifact::load_expecting(bytes, retained, |bytes| {
            Self::from_bytes(bytes, expected)
        })
    }

    /// [`Self::from_bytes`] under the caller's byte bound instead of the default ceiling.
    ///
    /// # Errors
    /// As [`Self::from_bytes`]; a file over `max_bytes` is `TooLarge`.
    pub fn from_bytes_within(
        bytes: &[u8],
        expected: &ExternalClaimIdentity,
        max_bytes: usize,
    ) -> Result<Self, IoError> {
        if bytes.len() > max_bytes {
            return Err(IoError::TooLarge);
        }
        expected.validate()?;
        let (metadata, [raw]): (ExternalClaimMetadata, _) =
            crate::artifact_codec::decode_sectioned_io(
                ARTIFACT_KIND,
                max_bytes,
                META_SECTION,
                &[VALUES_SECTION],
                "unsupported external claim layout",
                bytes,
            )?;
        if metadata.identity != *expected {
            return Err(IoError::Refused {
                code: antecedent_core::reason_code!("external_binding_mismatch"),
                message: "external_claim.identity_expected: claim identity differs from the consumer's checked contract".into(),
            });
        }
        if raw.len() != metadata.identity.quantities.len() * 8 {
            return Err(IoError::Convert("external claim value payload length mismatch".into()));
        }
        let values = crate::artifact_codec::f64s_from_le_bytes(&raw);
        Self::new(metadata, values)
    }

    /// As [`Self::from_bytes_within`], admitting only the artifact the consumer retained.
    ///
    /// The bytes bind to `retained`
    /// ([`crate::retained_artifact::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::from_bytes_within`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn from_bytes_within_expecting(
        bytes: &[u8],
        expected: &ExternalClaimIdentity,
        max_bytes: usize,
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
    ) -> Result<Self, IoError> {
        crate::retained_artifact::load_expecting(bytes, retained, |bytes| {
            Self::from_bytes_within(bytes, expected, max_bytes)
        })
    }
}

#[cfg(test)]
mod memory_limit_tests {
    use super::*;

    #[test]
    fn external_claim_artifact_in_refuses_over_a_small_memory_limit() {
        let ctx =
            antecedent_core::ExecutionContext::production_default(0).with_memory_limit(Some(1024));
        let bytes = vec![0u8; 4096];
        let identity = super::retained_tests::placeholder_identity();
        assert!(ExternalClaimArtifact::from_bytes_in(&bytes, &identity, &ctx).is_err());
    }
}

#[cfg(test)]
pub(crate) mod retained_tests {
    use super::*;
    use crate::retained_artifact::{RETAINED_ARTIFACT_REFUSAL, RetainedArtifactIdentity};

    /// An identity no artifact in these tests matches; the binding refuses or the loader does.
    pub(crate) fn placeholder_identity() -> ExternalClaimIdentity {
        ExternalClaimIdentity {
            causal_contract_id: "contract".into(),
            graph_id: "graph".into(),
            identification: "identified".into(),
            quantities: vec![],
            provider_id: "provider".into(),
            object_id: "object".into(),
            version_id: "version".into(),
            snapshot_id: "snapshot".into(),
            request_id: "request".into(),
            values_blake3: String::new(),
            trust: ExternalClaimTrust::ExternallyAttested,
            point_status: vec![],
            uncertainty_method: None,
            evidence_ids: vec![],
            assumption_ids: vec![],
            equivalence_ids: vec![],
            lineage: vec![],
            provider_meaning: "interventional_predictive".into(),
            capabilities: vec![],
            provider_fingerprint: String::new(),
            verification: None,
        }
    }

    #[test]
    fn external_claim_artifact_expecting_binds_the_retained_bytes() {
        let bytes: &[u8] = b"not an artifact";
        let retained = RetainedArtifactIdentity::of_bytes(bytes);
        let other = RetainedArtifactIdentity::of_bytes(b"another artifact");
        // ExternalClaimArtifact::from_bytes_expecting
        assert_eq!(
            format!(
                "{:?}",
                ExternalClaimArtifact::from_bytes_expecting(
                    bytes,
                    &crate::external_claim_artifact::retained_tests::placeholder_identity(),
                    &retained
                )
                .err()
            ),
            format!(
                "{:?}",
                ExternalClaimArtifact::from_bytes(
                    bytes,
                    &crate::external_claim_artifact::retained_tests::placeholder_identity()
                )
                .err()
            ),
        );
        let refused = format!(
            "{:?}",
            ExternalClaimArtifact::from_bytes_expecting(
                bytes,
                &crate::external_claim_artifact::retained_tests::placeholder_identity(),
                &other
            )
            .err()
        );
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
        // ExternalClaimArtifact::from_bytes_within_expecting
        assert_eq!(
            format!(
                "{:?}",
                ExternalClaimArtifact::from_bytes_within_expecting(
                    bytes,
                    &crate::external_claim_artifact::retained_tests::placeholder_identity(),
                    1 << 20,
                    &retained
                )
                .err()
            ),
            format!(
                "{:?}",
                ExternalClaimArtifact::from_bytes_within(
                    bytes,
                    &crate::external_claim_artifact::retained_tests::placeholder_identity(),
                    1 << 20
                )
                .err()
            ),
        );
        let refused = format!(
            "{:?}",
            ExternalClaimArtifact::from_bytes_within_expecting(
                bytes,
                &crate::external_claim_artifact::retained_tests::placeholder_identity(),
                1 << 20,
                &other
            )
            .err()
        );
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
    }

    #[test]
    fn external_claim_artifact_expecting_binds_the_retained_bytes_with_a_context_refuses_other_bytes()
     {
        let bytes: &[u8] = b"not an artifact";
        let _retained = RetainedArtifactIdentity::of_bytes(bytes);
        let other = RetainedArtifactIdentity::of_bytes(b"another artifact");
        let ctx = antecedent_core::ExecutionContext::production_default(0);
        for refused in [ExternalClaimArtifact::from_bytes_expecting_in(
            bytes,
            &crate::external_claim_artifact::retained_tests::placeholder_identity(),
            &other,
            &ctx,
        )
        .err()
        .map(|error| format!("{error:?}"))]
        {
            let refused = refused.expect("other bytes are refused");
            assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
        }
    }
}

#[cfg(test)]
mod identity_site_tests {
    use super::*;
    use crate::identity_site_laws::{multiset_laws, set_laws};
    use antecedent_contract::{
        CheckedCausalContract, DistributionMeaning, ExternalCapability, ExternalResponse,
        ExternalResult, ExternalResultHeader, ExternalScientificObject, ExternalTrustState,
        LawProviderContract, ProviderObjectIdentity, QuantityRole, bind_external_result,
    };
    use antecedent_core::IdentificationStatus;

    fn quantity(dose: u32) -> ScientificQuantity {
        ScientificQuantity {
            variable_id: "y".into(),
            variable_name: "y".into(),
            role: QuantityRole::Outcome,
            units: "mmHg".into(),
            population_id: "target".into(),
            regime_id: format!("do(a={dose})"),
            horizon: 0,
            functional_id: "mean".into(),
            conditioning: vec![],
            transform_id: "identity".into(),
        }
    }

    fn identity(capabilities: &[ExternalCapability]) -> Option<ExternalClaimIdentity> {
        let contract = CheckedCausalContract {
            graph_id: "graph-1".into(),
            identification: IdentificationStatus::NonparametricallyIdentified,
            estimand: (0..3).map(quantity).collect(),
            accepted_meanings: vec![DistributionMeaning::InterventionalPredictive],
            required_evidence_ids: vec!["factor:z".into()],
            required_assumption_ids: vec!["ignorability".into()],
            equivalences: vec![],
        };
        let response = ExternalResponse {
            header: ExternalResultHeader {
                object: ExternalScientificObject::Law(LawProviderContract {
                    identity: ProviderObjectIdentity {
                        provider_id: "lab".into(),
                        object_id: "curve".into(),
                        version_id: "v3".into(),
                        snapshot_id: "snap-9".into(),
                        request_id: "req-1".into(),
                    },
                    quantities: (0..3).map(quantity).collect(),
                    meaning: DistributionMeaning::InterventionalPredictive,
                    capabilities: capabilities.to_vec(),
                }),
                graph_id: "graph-1".into(),
                quantities: (0..3).map(quantity).collect(),
                evidence_ids: vec!["factor:z".into()],
                assumption_ids: vec!["ignorability".into()],
                trust: ExternalTrustState::ExternallyAttested { attestor: "lab".into() },
            },
            values: vec![1.0, 3.0, 5.0],
            uncertainty: ExternalUncertaintyMeaning::None,
            point_support: None,
        };
        let claim = bind_external_result(&contract, &ExternalResult::Response(response)).ok()?;
        ExternalClaimIdentity::from_claim(&claim, "checked-contract").ok()
    }

    /// Site `io_core.external_claim_artifact.ExternalClaimIdentity.from_claim_with_digest`:
    /// the provider's capabilities are a set.
    #[test]
    fn site_external_claim_capabilities_are_a_set() {
        let capabilities =
            [ExternalCapability::Mean, ExternalCapability::Sample, ExternalCapability::Quantile];
        set_laws(&capabilities, |items| identity(items).map(|identity| identity.capabilities));
    }

    /// Site `io_core.external_claim_artifact.ExternalClaimIdentity.compute_fingerprint`: the
    /// encoder sorts the capability names and keeps a repeat (validation refuses a sealed
    /// identity whose names are not strictly ascending).
    #[test]
    fn site_external_claim_fingerprint_capabilities_multiset() {
        let base = identity(&[ExternalCapability::Mean]).expect("a bound claim");
        let names = ["mean".to_owned(), "quantile".to_owned(), "sample".to_owned()];
        multiset_laws(&names, |items| {
            let mut edited = base.clone();
            edited.capabilities = items.to_vec();
            Some(edited.compute_fingerprint())
        });
    }
}
