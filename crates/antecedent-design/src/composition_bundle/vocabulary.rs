//! Vocabulary and node declarations for composition bundles.

use super::BundleStage;
use antecedent_contract::CompositionStage;
use antecedent_core::named_variants;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

// ---------------------------------------------------------------------------
// Vocabulary
// ---------------------------------------------------------------------------

/// What a node stands for.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum NodeKind {
    /// A causal contract or identified program.
    CausalContract,
    /// A native execution or a portable fit.
    ExecutionOrFit,
    /// A host-replayed cyclic posterior fit and action producer.
    CyclicPosteriorFit,
    /// A host-replayed trial IPW transport fit and decision producer.
    TrialIpwTransportFit,
    /// A host-replayed graph-imputation transport fit and decision.
    GraphImputationTransportFit,
    /// A host-replayed joint source-target effect fit and decision.
    JointTransportEffectFit,
    /// A host-replayed joint transport predictive fit.
    JointTransportPredictiveFit,
    /// A host-replayed trial IPW predictive fit.
    TrialIpwPredictiveFit,
    /// A host-replayed target feedback fit.
    CyclicTargetFeedbackFit,
    /// A host-replayed graph-imputation predictive fit.
    GraphImputationPredictiveFit,
    /// A host-replayed assessed bridge target-posterior predictive fit.
    AssessedBridgePosteriorFit,
    /// A host-replayed sequential policy reliability producer.
    SequentialPolicyReliabilityFit,
    /// A retained aligned sequential decision-draw carrier.
    SequentialDecisionDraws,
    /// A live sequential decision reliability diagnostic.
    SequentialReliabilityDiagnostic,
    /// A host-replayed decision over a retained predictive chain.
    PredictiveChainDecision,
    /// An external claim.
    ExternalClaim,
    /// An attestation of an external claim.
    Attestation,
    /// An evidence-relationship declaration ([`EvidenceRelationship`]).
    EvidenceRelationship,
    /// Quantity coordinates.
    QuantityCoordinates,
    /// Support, trust and calibration statements.
    SupportTrustCalibration,
    /// A portable distribution artifact.
    Distribution,
    /// A delayed-entry target-cause incidence interval replayed on its subject table.
    DelayedEntryIncidenceResult,
    /// A simultaneous delayed-entry difference band replayed on its subject table.
    DelayedEntrySurvivalBandResult,
    /// Sharp patient-level surrogate identification or its empirical plug-in readout.
    PatientSurrogateIdentification,
    /// An exact finite-law or sampled plug-in counterfactual transport point.
    CounterfactualTransportResult,
    /// A verified compact model that evaluates its retained prediction basis.
    CompactFittedEffectModel,
    /// A retained fitted model and weighted cohort replayed as one contrast mean.
    CohortDecisionSource,
    /// Whole-study input to the integrated optimal schedule procedure.
    IntegratedScheduleEvidence,
    /// Terminal optimal schedule set computed over joint evidence.
    IntegratedScheduleDecision,
    /// A replayed evidence ledger with its current source and result standings.
    EvidenceLedger,
    /// A declared point quantity selected from a still-valid ledger pool.
    LedgerPooledResult,
    /// A four-decision regime value replayed from its source table.
    LongitudinalRegimeResult,
    /// A directly identified PAG functional or graphical nonidentification witness.
    PagIdentification,
    /// Replayed learned RPCMCI regimes and stability diagnostics.
    LearnedRpcmci,
    /// Replayable image of a declared scientific bridge.
    ScientificBridgeImage,
    /// Joint longitudinal treatment, MNAR and sampling sensitivity.
    LongitudinalJointSensitivity,
    /// A named transformation.
    Transformation,
    /// A decision contract.
    DecisionContract,
    /// A decision result.
    DecisionResult,
    /// A sensitivity artifact.
    Sensitivity,
    /// A study ranking.
    StudyRanking,
    /// A source-law binding to terminal decision state and study ranking.
    Rollout,
    /// An inverse functional query with its forward evidence and result table.
    InverseQuery,
    /// An identification-repair search report.
    RepairReport,
    /// Independently checked historical selective execution receipt; no live state.
    RecalculationReceipt,
    /// Independently checked frozen same-row scores for their supported retarget operation.
    FrozenScores,
    /// An observation query: a conditional or interventional law, a posterior, a
    /// required-observation count, or aligned draws of parameter redraw.
    ObservationQuery,
    /// A scientific bridge: a mean, or aligned draws, carried to another
    /// quantity under declared assumptions.
    ScientificBridge,
    /// A propagation chain: uncertain quantities carried through several
    /// transformations, with the summary of every stage.
    PropagationChain,
}

named_variants! {
    NodeKind {
        CausalContract => "causal_contract",
        ExecutionOrFit => "execution_or_fit",
        CyclicPosteriorFit => "cyclic_posterior_fit",
        TrialIpwTransportFit => "trial_ipw_transport_fit",
        GraphImputationTransportFit => "graph_imputation_transport_fit",
        JointTransportEffectFit => "joint_transport_effect_fit",
        JointTransportPredictiveFit => "joint_transport_predictive_fit",
        TrialIpwPredictiveFit => "trial_ipw_predictive_fit",
        CyclicTargetFeedbackFit => "cyclic_target_feedback_fit",
        GraphImputationPredictiveFit => "graph_imputation_predictive_fit",
        AssessedBridgePosteriorFit => "assessed_bridge_posterior_fit",
        SequentialPolicyReliabilityFit => "sequential_policy_reliability_fit",
        SequentialDecisionDraws => "sequential_decision_draws",
        SequentialReliabilityDiagnostic => "sequential_reliability_diagnostic",
        PredictiveChainDecision => "predictive_chain_decision",
        ExternalClaim => "external_claim",
        Attestation => "attestation",
        EvidenceRelationship => "evidence_relationship",
        QuantityCoordinates => "quantity_coordinates",
        SupportTrustCalibration => "support_trust_calibration",
        Distribution => "distribution",
        DelayedEntryIncidenceResult => "delayed_entry_incidence_result",
        DelayedEntrySurvivalBandResult => "delayed_entry_survival_band_result",
        PatientSurrogateIdentification => "patient_surrogate_identification",
        CounterfactualTransportResult => "counterfactual_transport_result",
        CompactFittedEffectModel => "compact_fitted_effect_model",
        CohortDecisionSource => "cohort_decision_source",
        IntegratedScheduleEvidence => "integrated_schedule_evidence",
        IntegratedScheduleDecision => "integrated_schedule_decision",
        EvidenceLedger => "evidence_ledger",
        LedgerPooledResult => "ledger_pooled_result",
        LongitudinalRegimeResult => "longitudinal_regime_result",
        PagIdentification => "pag_identification",
        LearnedRpcmci => "learned_rpcmci",
        ScientificBridgeImage => "scientific_bridge_image",
        LongitudinalJointSensitivity => "longitudinal_joint_sensitivity",
        Transformation => "transformation",
        DecisionContract => "decision_contract",
        DecisionResult => "decision_result",
        Sensitivity => "sensitivity",
        StudyRanking => "study_ranking",
        Rollout => "rollout",
        InverseQuery => "inverse_query",
        RepairReport => "repair_report",
        RecalculationReceipt => "recalculation_receipt",
        FrozenScores => "frozen_scores",
        ObservationQuery => "observation_query",
        ScientificBridge => "scientific_bridge",
        PropagationChain => "propagation_chain",
    }
}

impl NodeKind {
    /// The lineage stage the kind occupies in the bundle's Merkle chain.
    #[must_use]
    pub const fn stage(self) -> CompositionStage {
        match self {
            Self::CausalContract => CompositionStage::CausalContract,
            Self::ExecutionOrFit
            | Self::CyclicPosteriorFit
            | Self::TrialIpwTransportFit
            | Self::GraphImputationTransportFit
            | Self::JointTransportEffectFit
            | Self::JointTransportPredictiveFit
            | Self::TrialIpwPredictiveFit
            | Self::CyclicTargetFeedbackFit
            | Self::GraphImputationPredictiveFit
            | Self::AssessedBridgePosteriorFit
            | Self::SequentialPolicyReliabilityFit
            | Self::SequentialDecisionDraws
            | Self::Distribution
            | Self::DelayedEntryIncidenceResult
            | Self::DelayedEntrySurvivalBandResult
            | Self::PatientSurrogateIdentification
            | Self::CounterfactualTransportResult
            | Self::CompactFittedEffectModel
            | Self::CohortDecisionSource
            | Self::LedgerPooledResult
            | Self::LongitudinalRegimeResult
            | Self::FrozenScores => CompositionStage::DistributionArtifact,
            Self::ExternalClaim | Self::Attestation => CompositionStage::ExternalProvider,
            Self::EvidenceRelationship
            | Self::EvidenceLedger
            | Self::PagIdentification
            | Self::QuantityCoordinates
            | Self::LearnedRpcmci
            | Self::SupportTrustCalibration
            | Self::IntegratedScheduleEvidence
            | Self::RepairReport
            | Self::RecalculationReceipt => CompositionStage::Evidence,
            Self::Transformation | Self::Rollout => CompositionStage::Transformation,
            Self::DecisionContract => CompositionStage::DecisionContract,
            Self::SequentialReliabilityDiagnostic
            | Self::PredictiveChainDecision
            | Self::IntegratedScheduleDecision
            | Self::DecisionResult
            | Self::InverseQuery
            | Self::ObservationQuery
            | Self::ScientificBridge
            | Self::ScientificBridgeImage
            | Self::PropagationChain => CompositionStage::Claim,
            Self::Sensitivity | Self::LongitudinalJointSensitivity => {
                CompositionStage::SensitivityInput
            }
            Self::StudyRanking => CompositionStage::StudyRankingProvider,
        }
    }

    /// Stage a recomputed identity that differs from the declared one fails at:
    /// a value-bearing artifact was altered, any other was swapped.
    pub(super) const fn identity_mismatch_stage(self) -> BundleStage {
        match self {
            Self::QuantityCoordinates
            | Self::IntegratedScheduleDecision
            | Self::DelayedEntryIncidenceResult
            | Self::DelayedEntrySurvivalBandResult
            | Self::PatientSurrogateIdentification
            | Self::CounterfactualTransportResult
            | Self::LedgerPooledResult
            | Self::LongitudinalRegimeResult
            | Self::DecisionResult
            | Self::Sensitivity
            | Self::LongitudinalJointSensitivity
            | Self::StudyRanking
            | Self::Rollout
            | Self::InverseQuery
            | Self::ObservationQuery
            | Self::ScientificBridge
            | Self::ScientificBridgeImage
            | Self::PropagationChain => BundleStage::TamperedQuantity,
            _ => BundleStage::SwappedEvidence,
        }
    }
}

/// How two pieces of evidence depend on each other (the C1 vocabulary, declared
/// locally until that module is shared).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum EvidenceRelationship {
    /// Both rest on the same data.
    SharedData,
    /// Both rest on the same prior.
    SharedPrior,
    /// Both rest on the same fitted model.
    SharedFittedModel,
    /// The dependence is not known.
    UnknownDependence,
    /// The evidence is independent.
    Independent,
}

named_variants! {
    EvidenceRelationship {
        SharedData => "shared_data",
        SharedPrior => "shared_prior",
        SharedFittedModel => "shared_fitted_model",
        UnknownDependence => "unknown_dependence",
        Independent => "independent",
    }
}

/// What a reference node needs the consumer to supply.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderOrData {
    /// A provider or callback at an exact request.
    Provider {
        /// Provider service identity.
        provider_id: String,
        /// Provider input or model snapshot.
        snapshot_id: String,
        /// Exact request fingerprint the provider must answer.
        request_fingerprint: String,
    },
    /// A data snapshot with the digest it must have.
    Data {
        /// Snapshot identity.
        snapshot_id: String,
        /// Expected content digest.
        digest: String,
    },
}

impl ProviderOrData {
    /// The fields in order, after the kind.
    fn fields(&self) -> Vec<&str> {
        match self {
            Self::Provider { provider_id, snapshot_id, request_fingerprint } => {
                vec![provider_id.as_str(), snapshot_id.as_str(), request_fingerprint.as_str()]
            }
            Self::Data { snapshot_id, digest } => vec![snapshot_id.as_str(), digest.as_str()],
        }
    }

    /// Whether the v1 `|`-joined form is unambiguous: no field contains `|`.
    pub(super) fn is_v1_plain(&self) -> bool {
        self.fields().iter().all(|field| !field.contains('|'))
    }

    /// The v2 form: the kind and every field framed, so a `|` inside a field cannot move
    /// content to the next field.
    pub(super) fn write_v2(&self, writer: &mut antecedent_core::CanonicalWriter) {
        let kind = match self {
            Self::Provider { .. } => "provider",
            Self::Data { .. } => "data",
        };
        writer.text("requires.v2").text(kind).texts(&self.fields());
    }

    pub(super) fn canonical(&self) -> String {
        match self {
            Self::Provider { provider_id, snapshot_id, request_fingerprint } => {
                format!("provider|{provider_id}|{snapshot_id}|{request_fingerprint}")
            }
            Self::Data { snapshot_id, digest } => format!("data|{snapshot_id}|{digest}"),
        }
    }
}

/// Where a node's content lives.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum NodeSource {
    /// An artifact the consumer can decode and verify independently.
    Embedded {
        /// The artifact's container bytes.
        bytes: Vec<u8>,
    },
    /// An artifact held elsewhere: it needs a supplied provider or data source
    /// and is never claimed replayed.
    Reference {
        /// Identity of the referenced artifact.
        identity: String,
        /// What must be supplied to resolve it.
        requires: ProviderOrData,
    },
}

/// One node of the composed result.
#[derive(Clone, Debug, PartialEq)]
pub struct BundleNode {
    /// Identity within the bundle.
    pub id: String,
    /// What the node stands for.
    pub kind: NodeKind,
    /// Declared identity of the node's artifact (for an embedded node, the
    /// identity its verifier must recompute; for a reference, the referenced one).
    pub identity: String,
    /// Embedded bytes or an external reference.
    pub source: NodeSource,
    /// Declared facts of a reference node (embedded nodes publish theirs through
    /// their verifier). Unverified.
    pub facts: BTreeMap<String, String>,
    /// Declared, unverified values of a reference node, kept so an inspected
    /// result survives when execution is unavailable.
    pub inspected: Vec<(String, f64)>,
}

impl BundleNode {
    /// An embedded node.
    #[must_use]
    pub fn embedded(id: &str, kind: NodeKind, identity: &str, bytes: Vec<u8>) -> Self {
        Self {
            id: id.to_owned(),
            kind,
            identity: identity.to_owned(),
            source: NodeSource::Embedded { bytes },
            facts: BTreeMap::new(),
            inspected: Vec::new(),
        }
    }

    /// A reference node.
    #[must_use]
    pub fn reference(id: &str, kind: NodeKind, identity: &str, requires: ProviderOrData) -> Self {
        Self {
            id: id.to_owned(),
            kind,
            identity: identity.to_owned(),
            source: NodeSource::Reference { identity: identity.to_owned(), requires },
            facts: BTreeMap::new(),
            inspected: Vec::new(),
        }
    }

    /// Declare a fact on a reference node (ignored on an embedded node).
    #[must_use]
    pub fn with_fact(mut self, key: &str, value: &str) -> Self {
        if matches!(self.source, NodeSource::Reference { .. }) {
            self.facts.insert(key.to_owned(), value.to_owned());
        }
        self
    }

    /// Declare an inspected value on a reference node (ignored on an embedded node).
    #[must_use]
    pub fn with_inspected(mut self, key: &str, value: f64) -> Self {
        if matches!(self.source, NodeSource::Reference { .. }) {
            self.inspected.push((key.to_owned(), value));
        }
        self
    }
}

/// A dependency carrying the upstream node's Merkle digest.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BundleEdge {
    /// Upstream node.
    pub from: String,
    /// Dependent node.
    pub to: String,
    /// Merkle digest of the upstream node (lowercase hex).
    pub upstream_digest: String,
}

/// Bounds on a bundle, checked before any decode allocation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BundleLimits {
    /// Most container bytes.
    pub max_bundle_bytes: usize,
    /// Most nodes.
    pub max_nodes: usize,
    /// Most edges.
    pub max_edges: usize,
    /// Most bytes in one embedded artifact.
    pub max_embedded_bytes: usize,
}

impl BundleLimits {
    /// The limits `ctx` admits: the container and each embedded artifact may occupy up to its
    /// memory limit (unbounded when it sets none), and the node and edge counts follow, never
    /// below the defaults.
    #[must_use]
    pub fn within(ctx: &antecedent_core::ExecutionContext) -> Self {
        let budget = crate::error::read_budget(ctx);
        let default = Self::default();
        Self {
            max_bundle_bytes: budget.max(default.max_bundle_bytes),
            max_nodes: crate::error::budget_items(budget, 1 << 16, default.max_nodes),
            max_edges: crate::error::budget_items(budget, 1 << 13, default.max_edges),
            max_embedded_bytes: budget.max(default.max_embedded_bytes),
        }
    }
}

impl Default for BundleLimits {
    fn default() -> Self {
        Self {
            max_bundle_bytes: 64 * 1024 * 1024,
            max_nodes: 1_024,
            max_edges: 8_192,
            max_embedded_bytes: 16 * 1024 * 1024,
        }
    }
}
