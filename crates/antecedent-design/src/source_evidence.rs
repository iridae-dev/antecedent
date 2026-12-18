//! Independently consumed original source diagnostics and semantic contributor maps.
//!
//! Evidence preserves an existing scientific claim; importing it neither restores
//! executable state nor promotes provider trust or uncertainty calibration.

use crate::decision_artifact::{contract_from_json_refusal, contract_to_json};
use crate::decision_contract::DecisionContract;
use antecedent_contract::ScientificQuantity;
use antecedent_core::{blake3_hex, reason_code, to_hex};
use antecedent_io_core::quantity_wire::ScientificQuantityWire;
use antecedent_io_core::response_wire::{ResponseIdentificationWire, ResponseValueWire};
use antecedent_io_core::{AnalysisResultConsumption, replay_analysis_result};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::sync::Arc;

/// Default bound on a source-evidence envelope read from untrusted bytes; the `*_within`
/// readers admit what the execution context's memory limit allows instead.
pub const MAX_SOURCE_EVIDENCE_BYTES: usize = 16 * 1024 * 1024;
const MAGIC: &[u8] = b"ANTE-SOURCE-EVIDENCE-1\0";

/// Original scientific evidence or bounded declaration failed validation.
#[derive(Clone, Copy, Debug)]
pub struct SourceEvidenceError {
    /// Stable registered broad reason.
    pub code: &'static str,
    /// Stable exact detail.
    pub detail: &'static str,
}
impl std::fmt::Display for SourceEvidenceError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}: {}", self.code, self.detail)
    }
}
impl std::error::Error for SourceEvidenceError {}
fn invalid(detail: &'static str) -> SourceEvidenceError {
    SourceEvidenceError { code: reason_code!("invalid_argument"), detail }
}
/// Bytes that are not the evidence the consumer retained.
const fn not_retained() -> SourceEvidenceError {
    SourceEvidenceError {
        code: reason_code!("external_binding_mismatch"),
        detail: antecedent_io_core::retained_artifact::RETAINED_ARTIFACT_REFUSAL,
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct EvidenceWire {
    source: Vec<u8>,
    contract: Option<String>,
    actions: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    external_identity: Option<antecedent_io_core::external_claim_artifact::ExternalClaimIdentity>,
}

/// Original recognized analysis result and an optional semantic functional mapping.
#[derive(Clone, Debug)]
pub struct SourceEvidence {
    source: Arc<[u8]>,
    original: Option<Arc<AnalysisResultConsumption>>,
    external: Option<Arc<antecedent_io_core::external_claim_artifact::ExternalClaimArtifact>>,
    manifest: Arc<antecedent_io_core::ArtifactManifest>,
    coordinates: Arc<[ScientificQuantity]>,
    contract: Option<DecisionContract>,
    actions: Vec<String>,
}
impl SourceEvidence {
    /// Consume the original contracted result; diagnostics always come from that result.
    /// # Errors
    /// Invalid bytes, absent original claim, absent response coordinates or invalid scopes.
    pub fn from_result(bytes: &[u8]) -> Result<Self, SourceEvidenceError> {
        Self::from_result_bounded(bytes, MAX_SOURCE_EVIDENCE_BYTES)
    }
    /// [`Self::from_result`] admitting the sizes `ctx`'s memory limit allows instead of the
    /// untrusted-input default of [`MAX_SOURCE_EVIDENCE_BYTES`].
    /// # Errors
    /// As [`Self::from_result`].
    pub fn from_result_within(
        bytes: &[u8],
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Self, SourceEvidenceError> {
        Self::from_result_bounded(bytes, crate::error::read_budget(ctx))
    }

    /// [`Self::from_result_within`], admitting only the artifact the consumer retained: the bytes bind to
    /// `retained` before they are read.
    ///
    /// # Errors
    /// As [`Self::from_result_within`], and `external_binding_mismatch` when the bytes are not the retained
    /// artifact.
    pub fn from_result_expecting_within(
        bytes: &[u8],
        retained: &antecedent_io_core::RetainedArtifactIdentity,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Self, SourceEvidenceError> {
        antecedent_io_core::bind_retained_artifact(bytes, retained).map_err(|_| not_retained())?;
        Self::from_result_within(bytes, ctx)
    }
    fn from_result_bounded(bytes: &[u8], max: usize) -> Result<Self, SourceEvidenceError> {
        if bytes.len() > max {
            return Err(invalid(antecedent_core::reason_details::source_evidence::LIMITS_EXCEEDED));
        }
        let manifest = antecedent_io_core::EncodedArtifact::read_selective(
            std::io::Cursor::new(bytes),
            &std::collections::HashSet::new(),
        )
        .map_err(|_| {
            invalid(antecedent_core::reason_details::source_evidence::INVALID_SOURCE_ARTIFACT)
        })?
        .manifest;
        let logical_bytes = manifest
            .sections
            .iter()
            .try_fold(0_u64, |total, section| total.checked_add(section.uncompressed_size))
            .ok_or_else(|| {
                invalid(antecedent_core::reason_details::source_evidence::LIMITS_EXCEEDED)
            })?;
        if usize::try_from(logical_bytes).ok().is_none_or(|logical| logical > max) {
            return Err(invalid(antecedent_core::reason_details::source_evidence::LIMITS_EXCEEDED));
        }
        let original = replay_analysis_result(bytes).map_err(|_| {
            invalid(antecedent_core::reason_details::source_evidence::INVALID_SOURCE_ARTIFACT)
        })?;
        if !original.acceptance.recognized
            || !original.acceptance.claim_present
            || original.contract.is_none()
            || !Self::verified_but_for_declared_dependencies(&original.acceptance)
        {
            return Err(invalid(
                antecedent_core::reason_details::source_evidence::SOURCE_UNVERIFIED,
            ));
        }
        let response = original.body.response.as_ref().ok_or_else(|| {
            invalid(antecedent_core::reason_details::source_evidence::RESPONSE_UNAVAILABLE)
        })?;
        let coordinates = response
            .coordinates
            .as_ref()
            .filter(|coordinates| !coordinates.is_empty())
            .ok_or_else(|| {
                invalid(antecedent_core::reason_details::source_evidence::COORDINATES_UNAVAILABLE)
            })?
            .iter()
            .cloned()
            .map(ScientificQuantity::try_from)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| {
                invalid(antecedent_core::reason_details::source_evidence::INVALID_COORDINATES)
            })?;
        for diagnostic in &response.support.diagnostics {
            match diagnostic.scope.as_deref().unwrap_or("global") {
                "per_coordinate" if diagnostic.values.len() == coordinates.len() => {}
                "global" => {}
                "inapplicable" if diagnostic.values.is_empty() => {}
                _ => {
                    return Err(invalid(
                        antecedent_core::reason_details::source_evidence::DIAGNOSTIC_SCOPE_MISMATCH,
                    ));
                }
            }
        }
        Ok(Self {
            manifest: Arc::new(manifest),
            source: Arc::from(bytes),
            original: Some(Arc::new(original)),
            external: None,
            coordinates: coordinates.into(),
            contract: None,
            actions: Vec::new(),
        })
    }

    /// [`Self::from_result`], admitting only the artifact the consumer retained: the bytes
    /// bind to `retained` ([`antecedent_io_core::bind_retained_artifact`]) before they are
    /// read.
    /// # Errors
    /// As [`Self::from_result`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn from_result_expecting(
        bytes: &[u8],
        retained: &antecedent_io_core::RetainedArtifactIdentity,
    ) -> Result<Self, SourceEvidenceError> {
        antecedent_io_core::bind_retained_artifact(bytes, retained).map_err(|_| not_retained())?;
        Self::from_result(bytes)
    }
    /// Whether the contract replayed with nothing unresolved except the declared
    /// `dependencies.*` gaps (operations and criteria the bytes alone cannot re-derive, which
    /// the retained source is later re-executed against). Any other unresolved reason is a
    /// reference that failed to verify, so a tampered contract is not admitted.
    fn verified_but_for_declared_dependencies(
        acceptance: &antecedent_contract::AcceptanceReport,
    ) -> bool {
        if acceptance.replayed_references {
            return acceptance.unresolved.is_empty();
        }
        !acceptance.unresolved.is_empty()
            && acceptance.unresolved.iter().all(|reason| reason.starts_with("dependencies."))
    }
    /// Original bound external artifact; independently validates full provider/request/quantity/value identity.
    /// Its declared support and ancestry are retained; absent numeric diagnostics remain explicitly unavailable.
    pub fn from_external(bytes: &[u8]) -> Result<Self, SourceEvidenceError> {
        use antecedent_io_core::external_claim_artifact::{
            ExternalClaimArtifact, ExternalClaimMetadata, MAX_EXTERNAL_CLAIM_ARTIFACT_BYTES,
        };
        if bytes.len() > MAX_EXTERNAL_CLAIM_ARTIFACT_BYTES {
            return Err(invalid(antecedent_core::reason_details::source_evidence::LIMITS_EXCEEDED));
        }
        let mut reader = antecedent_io_core::ArtifactReader::open_seek(std::io::Cursor::new(bytes))
            .map_err(|_| {
                invalid(antecedent_core::reason_details::source_evidence::INVALID_SOURCE_ARTIFACT)
            })?;
        let manifest = reader.manifest().clone();
        if manifest
            .sections
            .iter()
            .try_fold(0_u64, |sum, section| sum.checked_add(section.uncompressed_size))
            .is_none_or(|size| size > MAX_EXTERNAL_CLAIM_ARTIFACT_BYTES as u64)
        {
            return Err(invalid(antecedent_core::reason_details::source_evidence::LIMITS_EXCEEDED));
        }
        let metadata: ExternalClaimMetadata = antecedent_io_core::from_cbor(
            reader
                .load_section("external_claim.meta")
                .map_err(|_| {
                    invalid(
                        antecedent_core::reason_details::source_evidence::INVALID_SOURCE_ARTIFACT,
                    )
                })?
                .as_bytes(),
        )
        .map_err(|_| {
            invalid(antecedent_core::reason_details::source_evidence::INVALID_SOURCE_ARTIFACT)
        })?;
        let external =
            ExternalClaimArtifact::from_bytes(bytes, &metadata.identity).map_err(|_| {
                invalid(antecedent_core::reason_details::source_evidence::INVALID_SOURCE_ARTIFACT)
            })?;
        let coordinates = metadata
            .identity
            .quantities
            .into_iter()
            .map(ScientificQuantity::try_from)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| {
                invalid(antecedent_core::reason_details::source_evidence::INVALID_COORDINATES)
            })?;
        Ok(Self {
            source: Arc::from(bytes),
            original: None,
            external: Some(Arc::new(external)),
            manifest: Arc::new(manifest),
            coordinates: coordinates.into(),
            contract: None,
            actions: Vec::new(),
        })
    }

    /// [`Self::from_external`], admitting only the artifact the consumer retained: the bytes
    /// bind to `retained` ([`antecedent_io_core::bind_retained_artifact`]) before they are
    /// read.
    /// # Errors
    /// As [`Self::from_external`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn from_external_expecting(
        bytes: &[u8],
        retained: &antecedent_io_core::RetainedArtifactIdentity,
    ) -> Result<Self, SourceEvidenceError> {
        antecedent_io_core::bind_retained_artifact(bytes, retained).map_err(|_| not_retained())?;
        Self::from_external(bytes)
    }
    /// Whether this evidence describes an original checked native analysis, rather than external attestation.
    #[must_use]
    pub fn is_native_source(&self) -> bool {
        self.original.is_some()
    }
    /// Compare the full original scientific body, header and producing contract.
    /// This comparison alone is not execution evidence; only an opaque native issuer can resolve a dependency.
    pub fn require_same_source(&self, actual: &Self) -> Result<(), SourceEvidenceError> {
        if self.external.is_some() || actual.external.is_some() {
            return if self.external == actual.external {
                Ok(())
            } else {
                Err(invalid(
                    antecedent_core::reason_details::source_evidence::SOURCE_BINDING_MISMATCH,
                ))
            };
        }
        // A development stamp records the build flavour that sealed a manifest, not the source,
        // so a stored stamped manifest and a fresh unsealed one of the same source compare equal.
        let encode = |source: &Self| {
            let original = source.original_consumption()?;
            antecedent_io_core::to_cbor(&(
                source.manifest.without_development_stamp().as_ref(),
                &original.header,
                &original.body,
                &original.contract,
            ))
            .map_err(|_| {
                invalid(antecedent_core::reason_details::source_evidence::INVALID_SOURCE_ARTIFACT)
            })
        };
        if encode(self)? != encode(actual)? {
            return Err(invalid(
                antecedent_core::reason_details::source_evidence::SOURCE_BINDING_MISMATCH,
            ));
        }
        Ok(())
    }
    /// Original dependencies still requiring original-operation replay.
    #[must_use]
    pub fn unresolved(&self) -> &[Arc<str>] {
        self.original.as_ref().map_or(&[], |original| original.acceptance.unresolved.as_ref())
    }

    /// Retained original consumer output for source-backed adapters; no re-decoding or authority upgrade.
    #[doc(hidden)]
    pub fn original_consumption(&self) -> Result<&AnalysisResultConsumption, SourceEvidenceError> {
        self.original.as_deref().ok_or_else(|| {
            invalid(antecedent_core::reason_details::source_evidence::RESOLUTION_SCOPE_UNSUPPORTED)
        })
    }

    /// Original producer artifact label, retained verbatim for native replay.
    #[must_use]
    pub fn artifact_id(&self) -> &str {
        &self.manifest.artifact_id
    }

    /// Scientific coordinates retained in original source order.
    #[must_use]
    pub fn coordinates(&self) -> &[ScientificQuantity] {
        &self.coordinates
    }
    /// Original independently consumed result bytes.
    #[must_use]
    pub fn original_bytes(&self) -> &[u8] {
        &self.source
    }
    /// Bind contributors to actual utility expressions; no local diagnostic is synthesized.
    /// The declaration size is bounded by the active workflow's memory limit, or the
    /// untrusted-artifact default outside one.
    /// # Errors
    /// Invalid contract, unknown/duplicate action or excessive declaration size.
    pub fn project(&self, text: &str, actions: &[String]) -> Result<Self, SourceEvidenceError> {
        self.project_bounded(
            text,
            actions,
            antecedent_io_core::artifact_admission::artifact_byte_ceiling_ambient(),
        )
    }
    /// [`Self::project`] admitting the declaration against `ctx`'s memory limit.
    /// # Errors
    /// As [`Self::project`].
    pub fn project_within(
        &self,
        text: &str,
        actions: &[String],
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Self, SourceEvidenceError> {
        self.project_bounded(text, actions, crate::error::read_budget(ctx))
    }
    fn project_bounded(
        &self,
        text: &str,
        actions: &[String],
        ceiling: usize,
    ) -> Result<Self, SourceEvidenceError> {
        // The declaration and the action list are held in memory: charge the text and each
        // action's text plus its `String` header against the ceiling.
        let held = actions.iter().fold(text.len(), |total, action| {
            total.saturating_add(action.len()).saturating_add(std::mem::size_of::<String>())
        });
        if held > ceiling {
            return Err(invalid(antecedent_core::reason_details::source_evidence::LIMITS_EXCEEDED));
        }
        let contract = contract_from_json_refusal(text).map_err(|_| {
            invalid(antecedent_core::reason_details::source_evidence::INVALID_CONTRACT)
        })?;
        if actions.iter().enumerate().any(|(index, id)| {
            actions[..index].contains(id) || !contract.actions.iter().any(|action| &action.id == id)
        }) {
            return Err(invalid(antecedent_core::reason_details::source_evidence::ACTION_MISMATCH));
        }
        let mut result = self.clone();
        result.actions = actions.to_vec();
        result.contract = Some(contract);
        Ok(result)
    }
    /// Verify a mean-grid point claim against the original source values and snapshot.
    pub fn require_mean_source(
        &self,
        source: &crate::decision_eval::MeanSource,
    ) -> Result<(), SourceEvidenceError> {
        if let Some(external) = &self.external {
            let identity = &external.metadata().identity;
            if identity.snapshot_id != source.snapshot_id
                || identity.provider_id != source.provider_id
                || identity.causal_contract_id != source.causal_contract_id
                || source.coordinates.len() != source.means.len()
            {
                return Err(invalid(
                    antecedent_core::reason_details::source_evidence::POINT_BINDING_MISMATCH,
                ));
            }
            for (quantity, value) in source.coordinates.iter().zip(&source.means) {
                let index = self
                    .coordinates
                    .iter()
                    .position(|q| q.require_same_coordinate(quantity).is_ok())
                    .ok_or_else(|| invalid(antecedent_core::reason_details::source_evidence::POINT_BINDING_MISMATCH))?;
                if external.values()[index].to_bits() != value.to_bits() {
                    return Err(invalid(
                        antecedent_core::reason_details::source_evidence::POINT_BINDING_MISMATCH,
                    ));
                }
            }
            return Ok(());
        }
        let original = self.original_consumption()?;
        let response = original.body.response.as_ref().ok_or_else(|| {
            invalid(antecedent_core::reason_details::source_evidence::RESPONSE_UNAVAILABLE)
        })?;
        let ResponseIdentificationWire::PointIdentified(ResponseValueWire::Surface {
            mean, ..
        }) = &response.estimate
        else {
            return Err(invalid(
                antecedent_core::reason_details::source_evidence::POINT_BINDING_MISMATCH,
            ));
        };
        let snapshot =
            original.contract.as_ref().map(|contract| to_hex(&contract.identities.data_snapshot));
        if snapshot.as_deref() != Some(source.snapshot_id.as_str())
            || source.coordinates.len() != source.means.len()
        {
            return Err(invalid(
                antecedent_core::reason_details::source_evidence::POINT_BINDING_MISMATCH,
            ));
        }
        for (quantity, value) in source.coordinates.iter().zip(&source.means) {
            let index = self
                .coordinates
                .iter()
                .position(|coordinate| coordinate.require_same_coordinate(quantity).is_ok())
                .ok_or_else(|| {
                    invalid(
                        antecedent_core::reason_details::source_evidence::POINT_BINDING_MISMATCH,
                    )
                })?;
            if mean.get(index).is_none_or(|original| original.to_bits() != value.to_bits()) {
                return Err(invalid(
                    antecedent_core::reason_details::source_evidence::POINT_BINDING_MISMATCH,
                ));
            }
        }
        Ok(())
    }
    /// Require matching original coordinates and snapshot for a source-diagnostic citation.
    /// This citation does not verify numerical draw values or support native provider authority.
    pub fn require_quantity_binding(
        &self,
        quantities: &[ScientificQuantity],
        snapshot: &str,
    ) -> Result<(), SourceEvidenceError> {
        let expected = self
            .external
            .as_ref()
            .map(|external| external.metadata().identity.snapshot_id.clone())
            .or_else(|| {
                self.original
                    .as_ref()
                    .and_then(|original| original.contract.as_ref())
                    .map(|contract| to_hex(&contract.identities.data_snapshot))
            });
        if expected.as_deref() != Some(snapshot)
            || quantities.iter().any(|quantity| {
                !self
                    .coordinates
                    .iter()
                    .any(|coordinate| coordinate.require_same_coordinate(quantity).is_ok())
            })
        {
            return Err(invalid(
                antecedent_core::reason_details::source_evidence::POINT_BINDING_MISMATCH,
            ));
        }
        Ok(())
    }

    /// Query original diagnostics for a semantic coordinate, never by vector length alone.
    /// # Errors
    /// The supplied semantic coordinate does not occur in the original result.
    pub fn diagnostics_at(
        &self,
        quantity: &ScientificQuantity,
    ) -> Result<Value, SourceEvidenceError> {
        let index = self
            .coordinates
            .iter()
            .position(|coordinate| coordinate.require_same_coordinate(quantity).is_ok())
            .ok_or_else(|| {
                invalid(antecedent_core::reason_details::source_evidence::COORDINATE_MISMATCH)
            })?;
        if self.external.is_some() {
            return Ok(json!([]));
        }
        let original = self.original_consumption()?;
        let response = original.body.response.as_ref().ok_or_else(|| {
            invalid(antecedent_core::reason_details::source_evidence::RESPONSE_UNAVAILABLE)
        })?;
        Ok(Value::Array(response.support.diagnostics.iter().map(|diagnostic| {
            let scope = diagnostic.scope.as_deref().unwrap_or("global");
            json!({"id":diagnostic.id,"detail":diagnostic.detail,"scope":scope,
                "local_value": if scope == "per_coordinate" {Some(diagnostic.values[index])} else {None},
                "global_values": if scope == "global" {diagnostic.values.clone()} else {Vec::new()},
                "source_coordinate":ScientificQuantityWire::from(&self.coordinates[index])})
        }).collect()))
    }
    /// Typed ancestry derived from the independently consumed original contract and source.
    /// Recognition and derivation identity do not resolve the original numerical dependencies.
    pub fn provenance_chain(
        &self,
    ) -> Result<antecedent_contract::ProvenanceChain, SourceEvidenceError> {
        use antecedent_contract::{CompositionLink, CompositionStage, ProvenanceChain};
        if let Some(external) = &self.external {
            let chain = external.metadata().identity.provenance_chain().map_err(|_| {
                invalid(antecedent_core::reason_details::source_evidence::INVALID_SOURCE_ARTIFACT)
            })?;
            let mut links = chain.links().to_vec();
            let parent = links
                .last()
                .ok_or_else(|| {
                    invalid(
                        antecedent_core::reason_details::source_evidence::INVALID_SOURCE_ARTIFACT,
                    )
                })?
                .id
                .clone();
            let source = format!("source_artifact:{}", blake3_hex(&self.source));
            links.push(CompositionLink {
                id: source.clone(),
                stage: CompositionStage::Evidence,
                parents: vec![parent],
                declared_parent_digests: None,
            });
            if let Some(contract) = &self.contract {
                let decision = format!(
                    "decision_contract:{}",
                    contract.identity().map_err(|_| invalid(
                        antecedent_core::reason_details::source_evidence::INVALID_CONTRACT
                    ))?
                );
                links.push(CompositionLink {
                    id: decision.clone(),
                    stage: CompositionStage::DecisionContract,
                    parents: vec![],
                    declared_parent_digests: None,
                });
                links.push(CompositionLink {
                    id: "source_projection".into(),
                    stage: CompositionStage::Transformation,
                    parents: vec![source, decision],
                    declared_parent_digests: None,
                });
            }
            return ProvenanceChain::new(links).map_err(|_| {
                invalid(antecedent_core::reason_details::source_evidence::INVALID_SOURCE_ARTIFACT)
            });
        }
        let consumption = self.original_consumption()?;
        let original = consumption.contract.as_ref().ok_or_else(|| {
            invalid(antecedent_core::reason_details::source_evidence::INVALID_SOURCE_ARTIFACT)
        })?;
        let causal = format!("causal_contract:{}", to_hex(&original.seal));
        let data = format!("snapshot:{}", to_hex(&original.identities.data_snapshot));
        let program = format!("native_program:{}", to_hex(&original.identities.program));
        let source = format!("source_artifact:{}", to_hex(&consumption.artifact_digest));
        let link = |id: String, stage, parents: Vec<String>| CompositionLink {
            id,
            stage,
            parents,
            declared_parent_digests: None,
        };
        let mut links = vec![
            link(causal.clone(), CompositionStage::CausalContract, vec![]),
            link(data.clone(), CompositionStage::Data, vec![]),
            link(program.clone(), CompositionStage::Evidence, vec![causal, data]),
            link(source.clone(), CompositionStage::Evidence, vec![program]),
        ];
        let parent = if let Some(contract) = &self.contract {
            let decision = format!(
                "decision_contract:{}",
                contract.identity().map_err(|_| invalid(
                    antecedent_core::reason_details::source_evidence::INVALID_CONTRACT
                ))?
            );
            links.push(link(decision.clone(), CompositionStage::DecisionContract, vec![]));
            let transform = format!(
                "source_projection:{}",
                blake3_hex(&antecedent_io_core::to_cbor(&(&decision, &self.actions)).map_err(
                    |_| invalid(antecedent_core::reason_details::source_evidence::INVALID_CONTRACT)
                )?)
            );
            links.push(link(
                transform.clone(),
                CompositionStage::Transformation,
                vec![source, decision],
            ));
            transform
        } else {
            source
        };
        links.push(link("claim".into(), CompositionStage::Claim, vec![parent]));
        ProvenanceChain::new(links).map_err(|_| {
            invalid(antecedent_core::reason_details::source_evidence::INVALID_SOURCE_ARTIFACT)
        })
    }
    /// Original typed ancestry including verified Merkle parent links.
    pub fn lineage(&self) -> Result<Value, SourceEvidenceError> {
        let chain = self.provenance_chain()?;
        let mut links = Vec::with_capacity(chain.links().len());
        for link in chain.links() {
            let parent_digests = link
                .parents
                .iter()
                .map(|parent| {
                    chain
                        .digest_of(parent)
                        .map_err(|_| invalid(antecedent_core::reason_details::source_evidence::INVALID_SOURCE_ARTIFACT))
                })
                .collect::<Result<Vec<_>, _>>()?;
            links.push(json!({
                "id": link.id,
                "stage": link.stage.as_str(),
                "parents": link.parents,
                "digest": chain.digest_of(&link.id).map_err(|_| invalid(antecedent_core::reason_details::source_evidence::INVALID_SOURCE_ARTIFACT))?,
                "parent_digests": parent_digests
            }));
        }
        Ok(Value::Array(links))
    }
    /// Queryable original identities, diagnostics, warnings and semantic action contributors.
    #[must_use]
    pub fn summary(&self) -> Value {
        let contributors = self
            .contract
            .as_ref()
            .map(|contract| {
                self.actions
                    .iter()
                    .filter_map(|id| {
                        let action = contract.actions.iter().find(|action| &action.id == id)?;
                        let coordinates = action
                            .utility
                            .inputs_used()
                            .iter()
                            .filter_map(|index| {
                                let quantity = action.inputs.get(*index)?;
                                self.coordinates
                                    .iter()
                                    .find(|source| source.require_same_coordinate(quantity).is_ok())
                                    .map(ScientificQuantityWire::from)
                            })
                            .collect::<Vec<_>>();
                        Some(json!({"action_id":id,"source_coordinates":coordinates}))
                    })
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        if let Some(external) = &self.external {
            return json!({"source_artifact_digest":blake3_hex(&self.source),
                "source_kind":"external_bound_claim", "provenance_id":external.metadata().identity.provider_fingerprint, "source_execution":null, "original_acceptance":{"recognized":true,"claim_present":true,"replayed_references":false,"unresolved_dependencies":[],"restriction":"external attestation; original provider verification covers only its exact declared request"},
                "source_identities":external.metadata().identity, "lineage":self.lineage().unwrap_or(Value::Null),
                "coordinates":self.coordinates.iter().map(ScientificQuantityWire::from).collect::<Vec<_>>(),
                "diagnostics":[],"diagnostic_availability":"not_retained_by_original_external_claim_format", "warnings":[],
                "point_status":external.metadata().identity.point_status,"trust":external.metadata().identity.trust,
                "native_authority_issued":false,"calibration_support_issued":false,
                "contract_identity":self.contract.as_ref().and_then(|contract|contract.identity().ok()),"action_contributors":contributors,
                "scope":"original_external_source; no transformed numeric diagnostic or trust/calibration upgrade"});
        }
        let Some(original) = self.original.as_deref() else {
            return json!({"detail":antecedent_core::reason_details::source_evidence::RESOLUTION_SCOPE_UNSUPPORTED});
        };
        let Some(response) = original.body.response.as_ref() else {
            return json!({"detail":antecedent_core::reason_details::source_evidence::RESPONSE_UNAVAILABLE});
        };
        json!({"source_artifact_digest":to_hex(&original.artifact_digest),
            "original_acceptance": {"recognized":original.acceptance.recognized,"replayed_references":original.acceptance.replayed_references,"claim_present":original.acceptance.claim_present,"unresolved_dependencies":original.acceptance.unresolved.iter().map(AsRef::as_ref).collect::<Vec<_>>(),"restriction":original.acceptance.restriction.as_deref()},
            "source_identities":original.contract.as_ref().map(|contract| &contract.identities),
            "lineage":self.lineage().unwrap_or(Value::Null),
            "source_execution":original.contract.as_ref().and_then(|contract| contract.execution.as_ref()),
            "provenance_id":response.provenance_id,
            "coordinates":self.coordinates.iter().map(ScientificQuantityWire::from).collect::<Vec<_>>(),
            "diagnostics":response.support.diagnostics,"warnings":response.support.warnings,
            "point_status":response.support.point_status,"summary_support":response.support.status,
            "contract_identity":self.contract.as_ref().and_then(|contract| contract.identity().ok()),
            "action_contributors":contributors,
            "scope":"original_source_diagnostics; no transformed local diagnostic, executable state, trust upgrade or calibration support"})
    }
    /// Export original bytes and declarations; consumers rederive every diagnostic and mapping.
    pub fn export(&self) -> Result<Vec<u8>, SourceEvidenceError> {
        let mut bytes = MAGIC.to_vec();
        let wire = EvidenceWire {
            source: self.source.to_vec(),
            contract: self.contract.as_ref().map(contract_to_json).transpose().map_err(|_| {
                invalid(antecedent_core::reason_details::source_evidence::INVALID_CONTRACT)
            })?,
            actions: self.actions.clone(),
            external_identity: self
                .external
                .as_ref()
                .map(|external| external.metadata().identity.clone()),
        };
        ciborium::into_writer(&wire, &mut bytes).map_err(|_| {
            invalid(antecedent_core::reason_details::source_evidence::INVALID_ARTIFACT)
        })?;
        // Writing what was computed is always allowed; readers admit.
        // No sealed identity of its own (the external identity is optional); the content digest identifies it.
        antecedent_io_core::compiled_study::export_family_artifact(FAMILY_KIND, &[], &bytes)
            .map_err(|_| {
                invalid(antecedent_core::reason_details::source_evidence::INVALID_ARTIFACT)
            })
    }
    /// Independently consume original scientific result and rebuild semantic contributors.
    pub fn consume(bytes: &[u8]) -> Result<Self, SourceEvidenceError> {
        Self::consume_bounded(bytes, MAX_SOURCE_EVIDENCE_BYTES)
    }
    /// [`Self::consume`] admitting the sizes `ctx`'s memory limit allows instead of the
    /// untrusted-input default of [`MAX_SOURCE_EVIDENCE_BYTES`].
    /// # Errors
    /// As [`Self::consume`].
    pub fn consume_within(
        bytes: &[u8],
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Self, SourceEvidenceError> {
        Self::consume_bounded(bytes, crate::error::read_budget(ctx))
    }

    /// [`Self::consume_within`], admitting only the artifact the consumer retained: the bytes bind to
    /// `retained` before they are read.
    ///
    /// # Errors
    /// As [`Self::consume_within`], and `external_binding_mismatch` when the bytes are not the retained
    /// artifact.
    pub fn consume_expecting_within(
        bytes: &[u8],
        retained: &antecedent_io_core::RetainedArtifactIdentity,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Self, SourceEvidenceError> {
        antecedent_io_core::compiled_study::bind_family_container(bytes, retained)
            .map_err(|_| not_retained())?;
        Self::consume_within(bytes, ctx)
    }
    pub(crate) fn consume_bounded(bytes: &[u8], max: usize) -> Result<Self, SourceEvidenceError> {
        if bytes.len() > max {
            return Err(invalid(antecedent_core::reason_details::source_evidence::LIMITS_EXCEEDED));
        }
        let family = antecedent_io_core::compiled_study::open_family_artifact(bytes, FAMILY_KIND)
            .map_err(|_| {
            invalid(antecedent_core::reason_details::source_evidence::INVALID_ARTIFACT)
        })?;
        let bytes = family.bytes.as_slice();
        if !bytes.starts_with(MAGIC) {
            return Err(invalid(
                antecedent_core::reason_details::source_evidence::INVALID_ARTIFACT,
            ));
        }
        let mut remainder = &bytes[MAGIC.len()..];
        let wire: EvidenceWire = ciborium::from_reader(&mut remainder).map_err(|_| {
            invalid(antecedent_core::reason_details::source_evidence::INVALID_ARTIFACT)
        })?;
        if !remainder.is_empty() {
            return Err(invalid(
                antecedent_core::reason_details::source_evidence::INVALID_ARTIFACT,
            ));
        }
        let result = if let Some(expected) = wire.external_identity {
            let result = Self::from_external(&wire.source)?;
            let Some(external) = result.external.as_ref() else {
                return Err(invalid(
                    antecedent_core::reason_details::source_evidence::INVALID_SOURCE_ARTIFACT,
                ));
            };
            if external.metadata().identity != expected {
                return Err(invalid(
                    antecedent_core::reason_details::source_evidence::SOURCE_BINDING_MISMATCH,
                ));
            }
            result
        } else {
            Self::from_result_bounded(&wire.source, max)?
        };
        match wire.contract {
            Some(contract) => result.project(&contract, &wire.actions),
            None if wire.actions.is_empty() => Ok(result),
            None => Err(invalid(antecedent_core::reason_details::source_evidence::ACTION_MISMATCH)),
        }
    }

    /// [`Self::consume`], admitting only the artifact the consumer retained: the bytes
    /// bind to `retained` ([`antecedent_io_core::bind_retained_artifact`]) before they are
    /// read.
    /// # Errors
    /// As [`Self::consume`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn consume_expecting(
        bytes: &[u8],
        retained: &antecedent_io_core::RetainedArtifactIdentity,
    ) -> Result<Self, SourceEvidenceError> {
        antecedent_io_core::compiled_study::bind_family_container(bytes, retained)
            .map_err(|_| not_retained())?;
        Self::consume(bytes)
    }
}

/// Kind of the study-container node that holds the encoding.
const FAMILY_KIND: &str = "source_evidence";

#[cfg(test)]
mod retained_tests {
    use super::SourceEvidence;
    use crate::retained_test_support::{other_artifact, refused_as_not_retained, same_outcome};

    #[test]
    fn source_evidence_expecting_binds_the_retained_bytes() {
        let (bytes, retained) = antecedent_io_core::compiled_study::retained_fixture();
        // The analysis result a source is read from is not an exported container: its bytes
        // bind by their own digest.
        let raw = b"not an artifact".to_vec();
        let raw_retained = antecedent_io_core::RetainedArtifactIdentity::of_bytes(&raw);
        let other = other_artifact();
        same_outcome(
            &SourceEvidence::from_result(&raw),
            &SourceEvidence::from_result_expecting(&raw, &raw_retained),
        );
        refused_as_not_retained(&SourceEvidence::from_result_expecting(&raw, &other));
        same_outcome(
            &SourceEvidence::from_external(&raw),
            &SourceEvidence::from_external_expecting(&raw, &raw_retained),
        );
        refused_as_not_retained(&SourceEvidence::from_external_expecting(&raw, &other));
        same_outcome(
            &SourceEvidence::consume(&bytes),
            &SourceEvidence::consume_expecting(&bytes, &retained),
        );
        refused_as_not_retained(&SourceEvidence::consume_expecting(&bytes, &other));
    }

    #[test]
    fn source_evidence_expecting_binds_the_retained_bytes_with_a_context_refuses_other_bytes() {
        let (bytes, _retained) = antecedent_io_core::compiled_study::retained_fixture();
        let other = other_artifact();
        let ctx = antecedent_core::ExecutionContext::production_default(0);
        for refused in [
            SourceEvidence::consume_expecting_within(&bytes, &other, &ctx)
                .err()
                .map(|error| format!("{error:?}")),
            SourceEvidence::from_result_expecting_within(&bytes, &other, &ctx)
                .err()
                .map(|error| format!("{error:?}")),
        ] {
            let refused = refused.expect("other bytes are refused");
            assert!(
                refused.contains(antecedent_io_core::retained_artifact::RETAINED_ARTIFACT_REFUSAL),
                "{refused}"
            );
        }
    }
}
