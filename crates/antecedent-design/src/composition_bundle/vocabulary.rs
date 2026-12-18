//! Vocabulary and node declarations for composition bundles.

use super::BundleStage;
use antecedent_contract::CompositionStage;
use antecedent_core::named_variants;
use antecedent_stats::result_law::{ReadingChange, TableOperation};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

// ---------------------------------------------------------------------------
// Vocabulary
// ---------------------------------------------------------------------------

// This is the compatibility catalog for stored bundles. Keep the tag, Merkle stage, and
// mismatch classification together so a new artifact kind has one format declaration.
macro_rules! bundle_node_kinds {
    ($($(#[$attr:meta])* $kind:ident => $tag:literal, $stage:expr, $mismatch:ident,)+) => {
        /// The stored artifact or declaration a bundle node carries.
        #[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
        pub enum NodeKind {
            $($(#[$attr])* $kind,)+
        }

        named_variants! { NodeKind { $($kind => $tag,)+ } }

        impl NodeKind {
            /// The lineage stage the kind occupies in the bundle's Merkle chain.
            #[must_use]
            pub const fn stage(self) -> CompositionStage {
                match self { $(Self::$kind => $stage,)+ }
            }

            /// Classify the mismatch of a replayed identity with the declared identity.
            pub(super) const fn identity_mismatch_stage(self) -> BundleStage {
                match self { $(Self::$kind => BundleStage::$mismatch,)+ }
            }
        }
    };
}

// A decision's terminal role comes from its operation. The other catalog stages describe the
// stored artifact's provenance role, including artifacts that have no corresponding operation.
const fn terminal_stage(operation: TableOperation) -> CompositionStage {
    match operation.specification().groups[0].effect.reading {
        ReadingChange::Terminal => CompositionStage::Claim,
        _ => panic!("a terminal bundle result needs a terminal operation"),
    }
}

bundle_node_kinds! {
    /// A causal contract or identified program.
    CausalContract => "causal_contract", CompositionStage::CausalContract, SwappedEvidence,
    /// A native execution or a portable fit.
    ExecutionOrFit => "execution_or_fit", CompositionStage::DistributionArtifact, SwappedEvidence,
    /// A host-replayed cyclic posterior fit and action producer.
    CyclicPosteriorFit => "cyclic_posterior_fit", CompositionStage::DistributionArtifact, SwappedEvidence,
    /// A host-replayed trial IPW transport fit and decision producer.
    TrialIpwTransportFit => "trial_ipw_transport_fit", CompositionStage::DistributionArtifact, SwappedEvidence,
    /// A host-replayed graph-imputation transport fit and decision.
    GraphImputationTransportFit => "graph_imputation_transport_fit", CompositionStage::DistributionArtifact, SwappedEvidence,
    /// A host-replayed joint source-target effect fit and decision.
    JointTransportEffectFit => "joint_transport_effect_fit", CompositionStage::DistributionArtifact, SwappedEvidence,
    /// A host-replayed joint transport predictive fit.
    JointTransportPredictiveFit => "joint_transport_predictive_fit", CompositionStage::DistributionArtifact, SwappedEvidence,
    /// A host-replayed trial IPW predictive fit.
    TrialIpwPredictiveFit => "trial_ipw_predictive_fit", CompositionStage::DistributionArtifact, SwappedEvidence,
    /// A host-replayed target feedback fit.
    CyclicTargetFeedbackFit => "cyclic_target_feedback_fit", CompositionStage::DistributionArtifact, SwappedEvidence,
    /// A host-replayed graph-imputation predictive fit.
    GraphImputationPredictiveFit => "graph_imputation_predictive_fit", CompositionStage::DistributionArtifact, SwappedEvidence,
    /// A host-replayed assessed bridge target-posterior predictive fit.
    AssessedBridgePosteriorFit => "assessed_bridge_posterior_fit", CompositionStage::DistributionArtifact, SwappedEvidence,
    /// A host-replayed sequential policy reliability producer.
    SequentialPolicyReliabilityFit => "sequential_policy_reliability_fit", CompositionStage::DistributionArtifact, SwappedEvidence,
    /// A retained aligned sequential decision-draw carrier.
    SequentialDecisionDraws => "sequential_decision_draws", CompositionStage::DistributionArtifact, SwappedEvidence,
    /// A live sequential decision reliability diagnostic.
    SequentialReliabilityDiagnostic => "sequential_reliability_diagnostic", CompositionStage::Claim, SwappedEvidence,
    /// A host-replayed decision over a retained predictive chain.
    PredictiveChainDecision => "predictive_chain_decision", terminal_stage(TableOperation::Decide), SwappedEvidence,
    /// An external claim.
    ExternalClaim => "external_claim", CompositionStage::ExternalProvider, SwappedEvidence,
    /// An attestation of an external claim.
    Attestation => "attestation", CompositionStage::ExternalProvider, SwappedEvidence,
    /// An evidence-relationship declaration ([`EvidenceRelationship`]).
    EvidenceRelationship => "evidence_relationship", CompositionStage::Evidence, SwappedEvidence,
    /// Quantity coordinates.
    QuantityCoordinates => "quantity_coordinates", CompositionStage::Evidence, TamperedQuantity,
    /// Support, trust and calibration statements.
    SupportTrustCalibration => "support_trust_calibration", CompositionStage::Evidence, SwappedEvidence,
    /// A portable distribution artifact.
    Distribution => "distribution", CompositionStage::DistributionArtifact, SwappedEvidence,
    /// A delayed-entry target-cause incidence interval replayed on its subject table.
    DelayedEntryIncidenceResult => "delayed_entry_incidence_result", CompositionStage::DistributionArtifact, TamperedQuantity,
    /// A simultaneous delayed-entry difference band replayed on its subject table.
    DelayedEntrySurvivalBandResult => "delayed_entry_survival_band_result", CompositionStage::DistributionArtifact, TamperedQuantity,
    /// Sharp patient-level surrogate identification or its empirical plug-in readout.
    PatientSurrogateIdentification => "patient_surrogate_identification", CompositionStage::DistributionArtifact, TamperedQuantity,
    /// An exact finite-law or sampled plug-in counterfactual transport point.
    CounterfactualTransportResult => "counterfactual_transport_result", CompositionStage::DistributionArtifact, TamperedQuantity,
    /// A verified compact model that evaluates its retained prediction basis.
    CompactFittedEffectModel => "compact_fitted_effect_model", CompositionStage::DistributionArtifact, SwappedEvidence,
    /// A retained fitted model and weighted cohort replayed as one contrast mean.
    CohortDecisionSource => "cohort_decision_source", CompositionStage::DistributionArtifact, SwappedEvidence,
    /// Whole-study input to the integrated optimal schedule procedure.
    IntegratedScheduleEvidence => "integrated_schedule_evidence", CompositionStage::Evidence, SwappedEvidence,
    /// Terminal optimal schedule set computed over joint evidence.
    IntegratedScheduleDecision => "integrated_schedule_decision", terminal_stage(TableOperation::Decide), TamperedQuantity,
    /// A replayed evidence ledger with its current source and result standings.
    EvidenceLedger => "evidence_ledger", CompositionStage::Evidence, SwappedEvidence,
    /// A declared point quantity selected from a still-valid ledger pool.
    LedgerPooledResult => "ledger_pooled_result", CompositionStage::DistributionArtifact, TamperedQuantity,
    /// A four-decision regime value replayed from its source table.
    LongitudinalRegimeResult => "longitudinal_regime_result", CompositionStage::DistributionArtifact, TamperedQuantity,
    /// A directly identified PAG functional or graphical nonidentification witness.
    PagIdentification => "pag_identification", CompositionStage::Evidence, SwappedEvidence,
    /// Replayed learned RPCMCI regimes and stability diagnostics.
    LearnedRpcmci => "learned_rpcmci", CompositionStage::Evidence, SwappedEvidence,
    /// Replayable image of a declared scientific bridge.
    ScientificBridgeImage => "scientific_bridge_image", CompositionStage::Claim, TamperedQuantity,
    /// Joint longitudinal treatment, MNAR and sampling sensitivity.
    LongitudinalJointSensitivity => "longitudinal_joint_sensitivity", CompositionStage::SensitivityInput, TamperedQuantity,
    /// A named transformation.
    Transformation => "transformation", CompositionStage::Transformation, SwappedEvidence,
    /// A decision contract.
    DecisionContract => "decision_contract", CompositionStage::DecisionContract, SwappedEvidence,
    /// A decision result.
    DecisionResult => "decision_result", terminal_stage(TableOperation::Decide), TamperedQuantity,
    /// A sensitivity artifact.
    Sensitivity => "sensitivity", CompositionStage::SensitivityInput, TamperedQuantity,
    /// A study ranking.
    StudyRanking => "study_ranking", CompositionStage::StudyRankingProvider, TamperedQuantity,
    /// A source-law binding to terminal decision state and study ranking.
    Rollout => "rollout", CompositionStage::Transformation, TamperedQuantity,
    /// An inverse functional query with its forward evidence and result table.
    InverseQuery => "inverse_query", CompositionStage::Claim, TamperedQuantity,
    /// An identification-repair search report.
    RepairReport => "repair_report", CompositionStage::Evidence, SwappedEvidence,
    /// Independently checked historical selective execution receipt; no live state.
    RecalculationReceipt => "recalculation_receipt", CompositionStage::Evidence, SwappedEvidence,
    /// Independently checked frozen same-row scores for their supported retarget operation.
    FrozenScores => "frozen_scores", CompositionStage::DistributionArtifact, SwappedEvidence,
    /// An observation query: a conditional or interventional law, a posterior, a
    /// required-observation count, or aligned draws of parameter redraw.
    ObservationQuery => "observation_query", CompositionStage::Claim, TamperedQuantity,
    /// A scientific bridge: a mean, or aligned draws, carried to another
    /// quantity under declared assumptions.
    ScientificBridge => "scientific_bridge", CompositionStage::Claim, TamperedQuantity,
    /// A propagation chain: uncertain quantities carried through several
    /// transformations, with the summary of every stage.
    PropagationChain => "propagation_chain", CompositionStage::Claim, TamperedQuantity,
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
    /// memory limit (the untrusted default when it sets none), and the node and edge counts
    /// follow.
    #[must_use]
    pub fn within(ctx: &antecedent_core::ExecutionContext) -> Self {
        let budget = crate::error::read_budget(ctx);
        Self {
            max_bundle_bytes: budget,
            max_nodes: crate::error::budget_items(budget, 1 << 16),
            max_edges: crate::error::budget_items(budget, 1 << 13),
            max_embedded_bytes: budget,
        }
    }
}

impl Default for BundleLimits {
    fn default() -> Self {
        // Without a context in hand: the ambient memory limit, or the untrusted-input default.
        let budget = antecedent_io_core::artifact_admission::artifact_byte_ceiling_ambient();
        Self {
            max_bundle_bytes: budget,
            max_nodes: crate::error::budget_items(budget, 1 << 16),
            max_edges: crate::error::budget_items(budget, 1 << 13),
            max_embedded_bytes: budget,
        }
    }
}
