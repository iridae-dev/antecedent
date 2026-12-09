//! Finite source-law to terminal-decision and study-ranking binding.
//!
//! Consumption replays the original source and ranking consumers, projects one named
//! supported scalar coordinate, and checks the exact ordered prior and full decision
//! table. Source trust and calibration are retained; arithmetic replay grants no new
//! inference or provider-verification standing.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0
use antecedent_core::blake3_hex;

use crate::decision_artifact::source_digest;
use crate::design_ranking_artifact::{
    ConsumeExpectation, DecisionWire, DesignRankingArtifactError, DesignRankingArtifactWire,
    DesignRankingReadLimits, PriorWire, consume_wire as consume_ranking,
};
use antecedent_io_core::convert::{from_cbor, to_cbor};
use antecedent_io_core::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionTrust,
    DrawAlignment,
};
use antecedent_io_core::error::IoError;
use antecedent_io_core::quantity_wire::{DistributionMeaningWire, ScientificQuantityWire};
use serde::{Deserialize, Serialize};

/// Container kind for a finite rollout/study-update binding.
pub(crate) const ROLLOUT_KIND: &str = "rollout_state_v1";
/// Byte bound checked before decoding.
pub const MAX_ROLLOUT_BYTES: usize = 32 * 1024 * 1024;
const SECTION: &str = "state_binding.body";

/// Explicit interpretation of the actual source scalar law as the decision state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StateInterpretation {
    /// Actual parameter or causal-functional posterior realizations.
    PosteriorState,
    /// Actual interventional predictive realizations explicitly named `state`.
    InterventionalState,
}

/// Source identity and standing retained independently by a consumer.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RolloutSource {
    /// Complete scientific and provider coordinates.
    pub identity: DistributionIdentity,
    /// Original provider standing, never upgraded by replay.
    pub trust: DistributionTrust,
    /// Original inferential calibration label.
    pub calibration: DistributionCalibration,
}

/// Independently retained scientific inputs and terminal decision.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RolloutExpectation {
    /// Original source coordinates and standing.
    pub source: RolloutSource,
    /// Named scalar state coordinate.
    pub state: ScientificQuantityWire,
    /// Explicit scope of the state-law interpretation.
    pub interpretation: StateInterpretation,
    /// Digest of the complete original joint draws and coordinates.
    pub source_digest: String,
    /// Complete terminal actions, utilities, ordered prior and admissibility.
    pub decision: DecisionWire,
    /// Independently consumed study-ranking identity.
    pub ranking_identity: String,
}

/// Durable source, terminal-decision and ranking binding.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RolloutArtifact {
    /// Body schema version.
    pub version: u32,
    /// Scientific source and decision declaration.
    pub binding: RolloutExpectation,
    /// Original bounded source artifact; no provider is manufactured by consumption.
    pub source_artifact: Vec<u8>,
    /// Original ranking artifact, consumed through its existing verifier.
    pub ranking_artifact: Vec<u8>,
    /// Original scoped diagnostics cited by the finite law; this is not native row authority.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub source_evidence: Vec<u8>,
    /// Canonical digest of the full body.
    pub digest: String,
}

fn refused(detail: &'static str) -> IoError {
    IoError::Refused {
        code: antecedent_core::reason_code!("invalid_argument"),
        message: detail.into(),
    }
}
fn unsupported(detail: &'static str) -> IoError {
    IoError::Refused {
        code: antecedent_core::reason_code!("route_not_supported"),
        message: detail.into(),
    }
}

/// Sizes a reader admits of a stored rollout artifact. The defaults guard untrusted bytes;
/// [`Self::within`] derives them from an execution context's memory limit.
struct ReadBounds {
    container: usize,
    source_evidence: usize,
    source: usize,
    ranking: usize,
    items: usize,
    cells: usize,
    quantities: usize,
}

/// How much of the embedded artifacts a verification admits.
#[derive(Clone, Copy)]
enum Reader {
    /// The untrusted-input defaults.
    Untrusted,
    /// The sizes a byte budget allows.
    Budget(usize),
}

impl Reader {
    fn within(ctx: &antecedent_core::ExecutionContext) -> Self {
        Self::Budget(crate::error::read_budget(ctx))
    }

    fn source_evidence(self) -> usize {
        match self {
            Self::Untrusted => crate::source_evidence::MAX_SOURCE_EVIDENCE_BYTES,
            Self::Budget(budget) => budget,
        }
    }

    fn source_limits(self) -> antecedent_io_core::distribution_artifact::DistributionIntakeLimits {
        use antecedent_io_core::distribution_artifact::DistributionIntakeLimits;
        let default = DistributionIntakeLimits::default();
        match self {
            Self::Untrusted => default,
            Self::Budget(budget) => DistributionIntakeLimits {
                max_bytes: budget,
                max_draws: crate::error::budget_items(budget, 8),
                max_coordinates: crate::error::budget_items(budget, 8),
            },
        }
    }

    fn ranking(
        self,
        bytes: &[u8],
    ) -> Result<DesignRankingArtifactWire, DesignRankingArtifactError> {
        let limits = match self {
            Self::Untrusted => DesignRankingReadLimits::default(),
            Self::Budget(budget) => DesignRankingReadLimits::from_budget(budget),
        };
        DesignRankingArtifactWire::from_bytes_with_limits(bytes, &limits)
    }
}

impl ReadBounds {
    fn untrusted() -> Self {
        Self {
            container: MAX_ROLLOUT_BYTES,
            source_evidence: crate::source_evidence::MAX_SOURCE_EVIDENCE_BYTES,
            source: antecedent_io_core::distribution_artifact::MAX_DISTRIBUTION_ARTIFACT_BYTES,
            ranking: crate::design_ranking_artifact::MAX_DESIGN_RANKING_ARTIFACT_BYTES,
            items: 65_536,
            cells: 4 * 1024 * 1024,
            quantities: 1_024,
        }
    }

    fn within(ctx: &antecedent_core::ExecutionContext) -> Self {
        Self::from_budget(crate::error::read_budget(ctx))
    }

    fn from_budget(budget: usize) -> Self {
        Self {
            container: budget,
            source_evidence: budget,
            source: budget,
            ranking: budget,
            items: crate::error::budget_items(budget, 64),
            cells: crate::error::budget_items(budget, 8),
            quantities: crate::error::budget_items(budget, 4096),
        }
    }
}

impl RolloutArtifact {
    /// Bind a supplied source and an actually consumed ranking to the declared decision.
    ///
    /// # Errors
    /// Unsupported state-law meanings, missing support, mismatched ordered prior,
    /// decision, source standing or ranking identity refuse.
    pub fn new(
        source_artifact: Vec<u8>,
        ranking_artifact: Vec<u8>,
        binding: RolloutExpectation,
    ) -> Result<Self, IoError> {
        let mut value = Self {
            version: 1,
            binding,
            source_artifact,
            ranking_artifact,
            source_evidence: Vec::new(),
            digest: String::new(),
        };
        value.seal()?;
        value.verify_in(&value.binding, Reader::Budget(usize::MAX))?;
        Ok(value)
    }

    /// Attach original semantic diagnostics without asserting native law row origin.
    /// # Errors
    /// The original evidence must match the law coordinates and snapshot.
    pub fn with_source_evidence(mut self, bytes: Vec<u8>) -> Result<Self, IoError> {
        self.source_evidence = bytes;
        self.seal()?;
        self.verify_in(&self.binding, Reader::Budget(usize::MAX))?;
        Ok(self)
    }

    /// Independently consume the original scoped diagnostic citation, when retained.
    /// # Errors
    /// Malformed or semantically incompatible original evidence refuses.
    pub fn diagnostic_evidence(
        &self,
    ) -> Result<Option<crate::source_evidence::SourceEvidence>, IoError> {
        self.diagnostic_evidence_in(Reader::Untrusted)
    }

    /// [`Self::diagnostic_evidence`] admitting the sizes `ctx`'s memory limit allows instead of
    /// the untrusted-input defaults.
    /// # Errors
    /// As [`Self::diagnostic_evidence`].
    pub fn diagnostic_evidence_within(
        &self,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Option<crate::source_evidence::SourceEvidence>, IoError> {
        self.diagnostic_evidence_in(Reader::within(ctx))
    }

    fn diagnostic_evidence_in(
        &self,
        reader: Reader,
    ) -> Result<Option<crate::source_evidence::SourceEvidence>, IoError> {
        if self.source_evidence.is_empty() {
            return Ok(None);
        }
        let evidence = crate::source_evidence::SourceEvidence::consume_bounded(
            &self.source_evidence,
            reader.source_evidence(),
        )
        .map_err(|_| refused(antecedent_core::reason_details::rollout::SOURCE_EVIDENCE_MISMATCH))?;
        let quantities = self
            .binding
            .source
            .identity
            .quantities
            .iter()
            .cloned()
            .map(antecedent_contract::ScientificQuantity::try_from)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| {
                refused(antecedent_core::reason_details::rollout::SOURCE_EVIDENCE_MISMATCH)
            })?;
        evidence
            .require_quantity_binding(&quantities, &self.binding.source.identity.snapshot_id)
            .map_err(|_| refused(antecedent_core::reason_details::rollout::SOURCE_EVIDENCE_MISMATCH))?;
        Ok(Some(evidence))
    }

    /// Canonical body digest independent of container display identifiers.
    /// # Errors
    /// Wire encoding failure.
    pub fn recomputed_digest(&self) -> Result<String, IoError> {
        #[derive(Serialize)]
        struct DigestBody<'a> {
            version: u32,
            binding: &'a RolloutExpectation,
            source_artifact: &'a [u8],
            ranking_artifact: &'a [u8],
            #[serde(skip_serializing_if = "<[u8]>::is_empty")]
            source_evidence: &'a [u8],
            digest: &'static str,
        }
        let body = DigestBody {
            version: self.version,
            binding: &self.binding,
            source_artifact: &self.source_artifact,
            ranking_artifact: &self.ranking_artifact,
            source_evidence: &self.source_evidence,
            digest: "",
        };
        Ok(blake3_hex(&to_cbor(&body)?))
    }

    fn check_bounds(&self, bounds: &ReadBounds) -> Result<(), IoError> {
        let oversized_table = match &self.binding.decision.utility {
            crate::design_ranking_artifact::UtilityWire::Table { rows } => {
                rows.len() > bounds.items
                    || rows
                        .iter()
                        .try_fold(0_usize, |sum, row| sum.checked_add(row.len()))
                        .is_none_or(|cells| cells > bounds.cells)
            }
            crate::design_ranking_artifact::UtilityWire::Affine { coefficients } => {
                coefficients.len() > bounds.items
            }
        };
        if self.source_evidence.len() > bounds.source_evidence
            || self.source_artifact.len() > bounds.source
            || self.ranking_artifact.len() > bounds.ranking
            || self.binding.decision.action_ids.len() > bounds.items
            || self.binding.source.identity.quantities.len() > bounds.quantities
            || self.binding.decision.admissible.len() > bounds.items
            || oversized_table
            || matches!(&self.binding.decision.prior, PriorWire::Draws { states } if states.len() > bounds.items)
        {
            return Err(IoError::TooLarge);
        }
        Ok(())
    }
    /// Seal a body; sealing alone does not establish its scientific validity.
    /// # Errors
    /// Wire encoding failure.
    pub fn seal(&mut self) -> Result<(), IoError> {
        self.digest = self.recomputed_digest()?;
        Ok(())
    }
    /// Full terminal-decision fingerprint, also used across bundle ranking edges.
    /// # Errors
    /// Wire encoding failure.
    pub fn decision_digest(&self) -> Result<String, IoError> {
        decision_digest(&self.binding.decision)
    }

    /// Independently replay source projection and ranking under retained expectations.
    /// # Errors
    /// Malformed, unsupported, changed or semantically inconsistent inputs refuse.
    pub fn verify(&self, expected: &RolloutExpectation) -> Result<(), IoError> {
        self.verify_in(expected, Reader::Untrusted)
    }

    /// [`Self::verify`] reading the embedded source law, ranking and source evidence under the
    /// sizes `ctx`'s memory limit allows, so an artifact [`Self::from_bytes_within`] admitted is
    /// not refused here for size.
    /// # Errors
    /// As [`Self::verify`].
    pub fn verify_within(
        &self,
        expected: &RolloutExpectation,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<(), IoError> {
        self.verify_in(expected, Reader::within(ctx))
    }

    fn verify_in(&self, expected: &RolloutExpectation, reader: Reader) -> Result<(), IoError> {
        self.diagnostic_evidence_in(reader)?;
        if self.version != 1 || self.digest != self.recomputed_digest()? {
            return Err(refused(antecedent_core::reason_details::rollout::IDENTITY_MISMATCH));
        }
        if to_cbor(&self.binding)? != to_cbor(expected)? {
            return Err(refused(
                antecedent_core::reason_details::rollout::EXPECTED_BINDING_MISMATCH,
            ));
        }
        let source = DistributionArtifact::from_bytes_within(
            &self.source_artifact,
            &expected.source.identity,
            &reader.source_limits(),
        )?;
        let metadata = source.metadata();
        if metadata.trust != expected.source.trust
            || metadata.calibration != expected.source.calibration
        {
            return Err(refused(
                antecedent_core::reason_details::rollout::SOURCE_STANDING_MISMATCH,
            ));
        }
        if source_digest(&source) != expected.source_digest {
            return Err(refused(antecedent_core::reason_details::rollout::SOURCE_DIGEST_MISMATCH));
        }
        let coordinate =
            source.quantities().iter().position(|q| q == &expected.state).ok_or_else(|| {
                refused(antecedent_core::reason_details::rollout::STATE_COORDINATE_MISMATCH)
            })?;
        source.mean(coordinate)?; // invokes the existing actual support check
        if metadata.weights.is_some() || metadata.identity.alignment != DrawAlignment::Joint {
            return Err(unsupported(
                antecedent_core::reason_details::rollout::UNWEIGHTED_JOINT_STATE_REQUIRED,
            ));
        }
        let authorized = match expected.interpretation {
            StateInterpretation::PosteriorState => matches!(
                source.semantic(),
                DistributionMeaningWire::ParameterPosterior
                    | DistributionMeaningWire::CausalFunctionalPosterior
            ),
            StateInterpretation::InterventionalState => {
                source.semantic() == DistributionMeaningWire::InterventionalPredictive
                    && expected.state.functional_id == "state"
            }
        };
        if !authorized {
            return Err(unsupported(
                antecedent_core::reason_details::rollout::STATE_INTERPRETATION_MISMATCH,
            ));
        }
        let PriorWire::Draws { states } = &expected.decision.prior else {
            return Err(unsupported(
                antecedent_core::reason_details::rollout::FINITE_DRAW_STATE_REQUIRED,
            ));
        };
        if states.len() != source.n_draws()
            || states
                .iter()
                .zip(source.draws().chunks_exact(source.shape()[1]))
                .any(|(state, row)| state.to_bits() != row[coordinate].to_bits())
        {
            return Err(refused(antecedent_core::reason_details::rollout::ORDERED_PRIOR_MISMATCH));
        }
        let wire = reader.ranking(&self.ranking_artifact).map_err(|error| IoError::Refused {
            code: antecedent_core::reason_code!("invalid_argument"),
            message: format!("rollout.ranking_invalid: {error}"),
        })?;
        let ranking = consume_ranking(
            &wire,
            &ConsumeExpectation {
                artifact_identity: Some(expected.ranking_identity.clone()),
                decision_contract_identity: Some(expected.decision.contract_identity.clone()),
                ..ConsumeExpectation::default()
            },
        )
        .map_err(|error| IoError::Refused {
            code: antecedent_core::reason_code!("invalid_argument"),
            message: format!("rollout.ranking_invalid: {error}"),
        })?;
        if wire.decision != expected.decision || ranking.identity != expected.ranking_identity {
            return Err(refused(
                antecedent_core::reason_details::rollout::TERMINAL_DECISION_MISMATCH,
            ));
        }
        if !wire.source_digests.contains(&expected.source_digest) {
            return Err(refused(antecedent_core::reason_details::rollout::RANKING_SOURCE_MISMATCH));
        }
        Ok(())
    }

    /// Write a validated bounded checksummed container.
    /// # Errors
    /// Typed ancestry from the independently consumed original source and ranking.
    /// The finite state projection is bound to the original ordered ranking prior.
    /// # Errors
    /// Any original source/ranking refusal or invalid derivation chain.
    pub fn provenance_chain(&self) -> Result<antecedent_contract::ProvenanceChain, IoError> {
        self.provenance_chain_in(Reader::Untrusted)
    }

    /// [`Self::provenance_chain`] reading the embedded artifacts under the sizes `ctx`'s memory
    /// limit allows instead of the untrusted-input defaults.
    /// # Errors
    /// As [`Self::provenance_chain`].
    pub fn provenance_chain_within(
        &self,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<antecedent_contract::ProvenanceChain, IoError> {
        self.provenance_chain_in(Reader::within(ctx))
    }

    fn provenance_chain_in(
        &self,
        reader: Reader,
    ) -> Result<antecedent_contract::ProvenanceChain, IoError> {
        use antecedent_contract::{CompositionLink, CompositionStage, ProvenanceChain};
        self.verify_in(&self.binding, reader)?;
        let wire = reader
            .ranking(&self.ranking_artifact)
            .map_err(|_| refused(antecedent_core::reason_details::rollout::RANKING_INVALID))?;
        let ranking = wire
            .provenance_chain()
            .map_err(|_| refused(antecedent_core::reason_details::rollout::RANKING_INVALID))?;
        let causal = format!("causal_contract:{}", self.binding.source.identity.causal_contract_id);
        let data = format!("snapshot:{}", self.binding.source.identity.snapshot_id);
        let law = format!("distribution:{}", self.binding.source_digest);
        let state = format!("state_projection:{}", blake3_hex(&to_cbor(&self.binding.state)?));
        let link = |id, stage, parents| CompositionLink {
            id,
            stage,
            parents,
            declared_parent_digests: None,
        };
        let mut links = vec![
            link(causal.clone(), CompositionStage::CausalContract, vec![]),
            link(data.clone(), CompositionStage::Data, vec![]),
            link(law.clone(), CompositionStage::DistributionArtifact, vec![causal, data]),
            link(state.clone(), CompositionStage::Transformation, vec![law.clone()]),
        ];
        for original in ranking.links() {
            if original.id == law {
                continue;
            }
            let mut original = original.clone();
            if original.stage == CompositionStage::DecisionContract {
                original.parents.push(state.clone());
            }
            original.declared_parent_digests = None;
            links.push(original);
        }
        ProvenanceChain::new(links)
            .map_err(|_| refused(antecedent_core::reason_details::rollout::RANKING_INVALID))
    }

    /// Invalid body, empty display identity or oversized encoded artifact.
    pub fn to_bytes(&self, artifact_id: &str) -> Result<Vec<u8>, IoError> {
        self.verify(&self.binding)?;
        if artifact_id.trim().is_empty() {
            return Err(refused(antecedent_core::reason_details::rollout::ARTIFACT_ID_MISSING));
        }
        let body = to_cbor(self)?;
        antecedent_io_core::encode_container(
            &antecedent_io_core::ArtifactContainer {
                kind: ROLLOUT_KIND,
                note: "finite source-state terminal decision binding",
                // Writing what was computed is always allowed; readers admit.
                max_bytes: None,
                artifact_id,
                library_version: env!("CARGO_PKG_VERSION"),
            },
            &[antecedent_io_core::OutSection {
                id: SECTION,
                content_type: antecedent_io_core::CONTENT_CBOR,
                bytes: &body,
            }],
        )
        .map_err(|error| match error {
            antecedent_io_core::CodecError::Layout => {
                refused(antecedent_core::reason_details::rollout::ARTIFACT_KIND_MISMATCH)
            }
            antecedent_io_core::CodecError::MissingArtifactId => {
                refused(antecedent_core::reason_details::rollout::ARTIFACT_ID_MISSING)
            }
            other => other.into_io("rollout artifact"),
        })
    }

    /// Decode a bounded container; scientific verification remains explicit.
    /// # Errors
    /// Corruption, wrong kind/version or byte limits refuse before replay.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, IoError> {
        Self::read(bytes, &ReadBounds::untrusted())
    }

    /// [`Self::from_bytes`] admitting the sizes `ctx`'s memory limit allows instead of the
    /// untrusted-input defaults.
    /// # Errors
    /// As [`Self::from_bytes`].
    pub fn from_bytes_within(
        bytes: &[u8],
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Self, IoError> {
        Self::read(bytes, &ReadBounds::within(ctx))
    }

    /// [`Self::from_bytes_within`], admitting only the artifact the consumer retained: the bytes bind to
    /// `retained` before they are read.
    ///
    /// # Errors
    /// As [`Self::from_bytes_within`], and `external_binding_mismatch` when the bytes are not the retained
    /// artifact.
    pub fn from_bytes_expecting_within(
        bytes: &[u8],
        retained: &antecedent_io_core::RetainedArtifactIdentity,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Self, IoError> {
        antecedent_io_core::load_expecting(bytes, retained, |bytes| {
            Self::from_bytes_within(bytes, ctx)
        })
    }

    fn read(bytes: &[u8], bounds: &ReadBounds) -> Result<Self, IoError> {
        let parts =
            antecedent_io_core::decode_container(ROLLOUT_KIND, bounds.container, &[SECTION], bytes)
                .map_err(|error| match error {
                    antecedent_io_core::CodecError::Layout => {
                        refused(antecedent_core::reason_details::rollout::ARTIFACT_KIND_MISMATCH)
                    }
                    other => other.into_io("rollout artifact"),
                })?;
        let Ok([body]) = <[Vec<u8>; 1]>::try_from(parts) else {
            return Err(refused(antecedent_core::reason_details::rollout::ARTIFACT_KIND_MISMATCH));
        };
        let artifact: Self = from_cbor(&body)?;
        artifact.check_bounds(bounds)?;
        Ok(artifact)
    }

    /// [`Self::from_bytes`], admitting only the artifact the consumer retained: the bytes bind
    /// to `retained` ([`antecedent_io_core::bind_retained_artifact`]) before they are read.
    /// # Errors
    /// As [`Self::from_bytes`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn from_bytes_expecting(
        bytes: &[u8],
        retained: &antecedent_io_core::RetainedArtifactIdentity,
    ) -> Result<Self, IoError> {
        antecedent_io_core::load_expecting(bytes, retained, Self::from_bytes)
    }
}

/// Full prior/action/utility/admissibility fingerprint for a ranking edge.
/// # Errors
/// Wire encoding failure.
pub fn decision_digest(decision: &DecisionWire) -> Result<String, IoError> {
    Ok(blake3_hex(&to_cbor(decision)?))
}

/// Independently consume source-backed finite rollout bytes.
/// # Errors
/// Changed expectations, unsupported source law or inconsistent decision/ranking.
pub fn consume(bytes: &[u8], expected: &RolloutExpectation) -> Result<RolloutArtifact, IoError> {
    let artifact = RolloutArtifact::from_bytes(bytes)?;
    artifact.verify(expected)?;
    Ok(artifact)
}

/// [`consume`] admitting the sizes `ctx`'s memory limit allows instead of the untrusted-input
/// defaults.
/// # Errors
/// As [`consume`].
pub fn consume_within(
    bytes: &[u8],
    expected: &RolloutExpectation,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<RolloutArtifact, IoError> {
    let artifact = RolloutArtifact::from_bytes_within(bytes, ctx)?;
    artifact.verify_within(expected, ctx)?;
    Ok(artifact)
}

/// [`consume`], admitting only the artifact the consumer retained: the bytes bind to
/// `retained` ([`antecedent_io_core::bind_retained_artifact`]) before they are read.
/// # Errors
/// As [`consume`], and `external_binding_mismatch` when the bytes are not the retained
/// artifact.
pub fn consume_expecting(
    bytes: &[u8],
    expected: &RolloutExpectation,
    retained: &antecedent_io_core::RetainedArtifactIdentity,
) -> Result<RolloutArtifact, IoError> {
    antecedent_io_core::load_expecting(bytes, retained, |bytes| consume(bytes, expected))
}

/// [`consume_within`], admitting only the artifact the consumer retained.
/// # Errors
/// As [`consume_within`], and `external_binding_mismatch` when the bytes are not the retained
/// artifact.
pub fn consume_expecting_within(
    bytes: &[u8],
    expected: &RolloutExpectation,
    retained: &antecedent_io_core::RetainedArtifactIdentity,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<RolloutArtifact, IoError> {
    antecedent_io_core::load_expecting(bytes, retained, |bytes| {
        consume_within(bytes, expected, ctx)
    })
}

#[cfg(test)]
mod retained_tests {
    use super::RolloutArtifact;
    use crate::retained_test_support::{other_artifact, refused_as_not_retained, same_outcome};
    use antecedent_io_core::RetainedArtifactIdentity;

    // `consume_expecting` is `load_expecting` around `consume`, whose first step is
    // `RolloutArtifact::from_bytes`; building a `RolloutExpectation` needs a full source law,
    // so the binding is exercised through `from_bytes_expecting`.
    #[test]
    fn rollout_artifact_expecting_binds_the_retained_bytes() {
        let bytes = b"not an artifact".to_vec();
        let retained = RetainedArtifactIdentity::of_bytes(&bytes);
        same_outcome(
            &RolloutArtifact::from_bytes(&bytes),
            &RolloutArtifact::from_bytes_expecting(&bytes, &retained),
        );
        refused_as_not_retained(&RolloutArtifact::from_bytes_expecting(&bytes, &other_artifact()));
    }

    #[test]
    fn rollout_artifact_expecting_binds_the_retained_bytes_with_a_context_refuses_other_bytes() {
        let bytes = b"not an artifact".to_vec();
        let _retained = RetainedArtifactIdentity::of_bytes(&bytes);
        let ctx = antecedent_core::ExecutionContext::production_default(0);
        refused_as_not_retained(&RolloutArtifact::from_bytes_expecting_within(
            &bytes,
            &other_artifact(),
            &ctx,
        ));
    }
}
