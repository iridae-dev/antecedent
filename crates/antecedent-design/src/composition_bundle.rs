//! Portable composed result: the `composition_bundle_v1` artifact.
//!
//! A [`CompositionBundle`] is a typed directed graph. Its nodes are the parts of a
//! composed decision (causal contract, execution or fit, distribution artifact,
//! external claim and attestation, evidence-relationship declaration, quantity
//! coordinates, support/trust/calibration, transformation, decision contract and
//! result, sensitivity artifact, study ranking). Its edges are dependencies, and
//! each edge carries the Merkle digest of the upstream node, so a changed upstream
//! identity changes the digest of every dependent node and of the bundle.
//!
//! Every node is either [`NodeSource::Embedded`] (an artifact the consumer decodes
//! and verifies itself) or [`NodeSource::Reference`] (it needs a supplied provider
//! or data source, and is never claimed to have been replayed).
//!
//! # Crate placement
//!
//! The bundle lives in `antecedent-design`: `antecedent-io` sits below it and
//! cannot decode the decision, robust-result or study-ranking artifacts, while the
//! facade crate is the wrong layer for a wire format. The bundle itself does not
//! hard-depend on any artifact: embedded nodes are decoded through the
//! [`NodeVerifier`] implementations registered per [`NodeKind`] in a
//! [`BundleConsumer`], so an artifact crate or a host registers exactly the
//! consumers it trusts.
//!
//! # Verification order
//!
//! Version, size and container checks come first, then node kinds, then the
//! recomputation of every node and edge digest (a mismatch is
//! [`BundleStage::EdgeDigestMismatch`]), then the consumer's retained identity
//! ([`BundleStage::ExpectedIdentityMismatch`]). Only then are nodes verified; a
//! node-level failure is reported on that node and the rest of the bundle keeps its
//! inspected result.

mod producer_reference;
mod vocabulary;

pub use producer_reference::{
    CATALOG_ROLE_FACT, ProducerCheck, check_producer, node_kind_for_role, producer_identity,
    producer_reference,
};

pub use vocabulary::{
    BundleEdge, BundleLimits, BundleNode, EvidenceRelationship, NodeKind, NodeSource,
    ProviderOrData,
};

use std::collections::{BTreeMap, BTreeSet, HashMap};

use antecedent_contract::{
    CompositionLink, ExternalRefusal, ProvenanceChain, ProvenanceChainError,
};

use crate::signal::RefusalBuilder;
use antecedent_core::{CanonicalWriter, blake3_hex};
use antecedent_io_core::convert::to_cbor;
use antecedent_io_core::error::IoError;
use antecedent_io_core::reader::ArtifactReader;
use antecedent_io_core::wire::ArtifactKind;
use serde::{Deserialize, Serialize};

/// Artifact kind label of a composition bundle.
pub(crate) const BUNDLE_KIND: &str = "composition_bundle_v1";
/// Body format version this module reads and writes.
pub(crate) const BUNDLE_VERSION: u16 = 1;
const BODY_SECTION: &str = "bundle.body";

/// Fact key: the law a node supplies or a result rests on.
pub const FACT_LAW: &str = "law";
/// Fact value of [`FACT_LAW`]: aligned joint draws.
pub const LAW_JOINT: &str = "joint_draw";
/// Fact value of [`FACT_LAW`]: an external mean only.
pub const LAW_MEAN_ONLY: &str = "mean_only";
/// Fact key: the law a dependent node requires of its upstream nodes.
pub const FACT_REQUIRES_LAW: &str = "requires_law";
/// Fact key: digest of the quantity coordinates a node is stated over.
pub const FACT_QUANTITY_DIGEST: &str = "quantity_digest";
/// Fact key: digest of the evidence a node was assessed under.
pub const FACT_EVIDENCE_DIGEST: &str = "evidence_digest";
/// Fact key: the graph or data snapshot a node is bound to.
pub const FACT_SNAPSHOT: &str = "graph_or_snapshot";
/// Fact key: the exact provider request fingerprint a node answered.
pub const FACT_REQUEST: &str = "request_fingerprint";
/// Fact key: how far a value can be trusted, as declared.
pub const FACT_TRUST: &str = "trust";

/// Facts that must agree across an edge when both ends state them, with the
/// stage a disagreement fails at.
const BINDING_FACTS: [(&str, BundleStage); 4] = [
    (FACT_QUANTITY_DIGEST, BundleStage::TamperedQuantity),
    (FACT_EVIDENCE_DIGEST, BundleStage::SwappedEvidence),
    (FACT_SNAPSHOT, BundleStage::GraphOrSnapshotMismatch),
    (FACT_REQUEST, BundleStage::ProviderRequestChanged),
];

// ---------------------------------------------------------------------------
// Stages and errors
// ---------------------------------------------------------------------------

/// The structured stage a bundle refusal or node failure carries, under the
/// `composition_bundle` namespace.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum BundleStage {
    /// A quantity coordinate differs between connected nodes.
    TamperedQuantity,
    /// Evidence differs from the evidence the bundle declares.
    SwappedEvidence,
    /// A graph or data snapshot differs between connected nodes.
    GraphOrSnapshotMismatch,
    /// A node requires a law its upstream nodes do not supply.
    UnsupportedLaw,
    /// A supplied provider answered a different request.
    ProviderRequestChanged,
    /// A needed provider callback or data source was not supplied.
    CallbackUnavailable,
    /// The body format version is not supported.
    IncompatibleVersion,
    /// The bundle exceeds a size or count bound.
    Oversized,
    /// A node kind is unknown or has no registered verifier.
    UnknownNodeKind,
    /// A node or edge digest differs from its recomputation, or the graph is
    /// malformed.
    EdgeDigestMismatch,
    /// The bundle identity differs from the consumer's retained identity.
    ExpectedIdentityMismatch,
    /// Execution stopped because the shared cancellation token was set.
    ExecutionCancelled,
    /// An execution or artifact admission budget refused the operation.
    ResourceRefused,
}

impl BundleStage {
    /// Every stage.
    pub const ALL: [Self; 13] = [
        Self::TamperedQuantity,
        Self::SwappedEvidence,
        Self::GraphOrSnapshotMismatch,
        Self::UnsupportedLaw,
        Self::ProviderRequestChanged,
        Self::CallbackUnavailable,
        Self::IncompatibleVersion,
        Self::Oversized,
        Self::UnknownNodeKind,
        Self::EdgeDigestMismatch,
        Self::ExpectedIdentityMismatch,
        Self::ExecutionCancelled,
        Self::ResourceRefused,
    ];

    /// Stable `snake_case` name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TamperedQuantity => "tampered_quantity",
            Self::SwappedEvidence => "swapped_evidence",
            Self::GraphOrSnapshotMismatch => "graph_or_snapshot_mismatch",
            Self::UnsupportedLaw => "unsupported_law",
            Self::ProviderRequestChanged => "provider_request_changed",
            Self::CallbackUnavailable => "callback_unavailable",
            Self::IncompatibleVersion => "incompatible_version",
            Self::Oversized => "oversized",
            Self::UnknownNodeKind => "unknown_node_kind",
            Self::EdgeDigestMismatch => "edge_digest_mismatch",
            Self::ExpectedIdentityMismatch => "expected_identity_mismatch",
            Self::ExecutionCancelled => "execution_cancelled",
            Self::ResourceRefused => "resource_refused",
        }
    }

    /// Namespaced refusal detail, `composition_bundle.<stage>`.
    #[must_use]
    pub const fn detail(self) -> &'static str {
        match self {
            Self::TamperedQuantity => {
                antecedent_core::reason_details::composition_bundle::TAMPERED_QUANTITY
            }
            Self::SwappedEvidence => {
                antecedent_core::reason_details::composition_bundle::SWAPPED_EVIDENCE
            }
            Self::GraphOrSnapshotMismatch => {
                antecedent_core::reason_details::composition_bundle::GRAPH_OR_SNAPSHOT_MISMATCH
            }
            Self::UnsupportedLaw => {
                antecedent_core::reason_details::composition_bundle::UNSUPPORTED_LAW
            }
            Self::ProviderRequestChanged => {
                antecedent_core::reason_details::composition_bundle::PROVIDER_REQUEST_CHANGED
            }
            Self::CallbackUnavailable => {
                antecedent_core::reason_details::composition_bundle::CALLBACK_UNAVAILABLE
            }
            Self::IncompatibleVersion => {
                antecedent_core::reason_details::composition_bundle::INCOMPATIBLE_VERSION
            }
            Self::Oversized => antecedent_core::reason_details::composition_bundle::OVERSIZED,
            Self::UnknownNodeKind => {
                antecedent_core::reason_details::composition_bundle::UNKNOWN_NODE_KIND
            }
            Self::EdgeDigestMismatch => {
                antecedent_core::reason_details::composition_bundle::EDGE_DIGEST_MISMATCH
            }
            Self::ExpectedIdentityMismatch => {
                antecedent_core::reason_details::composition_bundle::EXPECTED_IDENTITY_MISMATCH
            }
            Self::ExecutionCancelled => {
                antecedent_core::reason_details::composition_bundle::EXECUTION_CANCELLED
            }
            Self::ResourceRefused => {
                antecedent_core::reason_details::composition_bundle::RESOURCE_REFUSED
            }
        }
    }

    /// Registered reason code the stage refuses under.
    #[must_use]
    pub fn code(self) -> &'static str {
        match self {
            Self::ExecutionCancelled => antecedent_core::reason_code!("cancelled_no_claim"),
            Self::ResourceRefused => antecedent_core::reason_code!("execution_resource_limit"),
            Self::TamperedQuantity => antecedent_core::reason_code!("quantity_semantics_mismatch"),
            Self::UnsupportedLaw => antecedent_core::reason_code!("joint_law_required"),
            Self::CallbackUnavailable => {
                antecedent_core::reason_code!("external_capability_missing")
            }
            Self::IncompatibleVersion => antecedent_core::reason_code!("schema_mismatch"),
            Self::Oversized | Self::UnknownNodeKind => {
                antecedent_core::reason_code!("invalid_argument")
            }
            Self::SwappedEvidence
            | Self::GraphOrSnapshotMismatch
            | Self::ProviderRequestChanged
            | Self::EdgeDigestMismatch
            | Self::ExpectedIdentityMismatch => {
                antecedent_core::reason_code!("external_binding_mismatch")
            }
        }
    }
}

/// Why a bundle could not be built or consumed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum BundleError {
    /// A structured refusal at a named stage.
    Refused {
        /// Failed stage.
        stage: BundleStage,
        /// What was refused.
        reason: String,
        /// Offending node, when there is one.
        offending: Option<String>,
    },
    /// The container itself is corrupt or unreadable.
    Container(Box<IoError>),
}

impl BundleError {
    /// The failed stage, for a structured refusal.
    #[must_use]
    pub fn stage(&self) -> Option<BundleStage> {
        match self {
            Self::Refused { stage, .. } => Some(*stage),
            Self::Container(_) => None,
        }
    }

    /// Structured refusal with a `composition_bundle.<stage>` detail.
    #[must_use]
    pub fn to_refusal(&self) -> Option<ExternalRefusal> {
        match self {
            Self::Refused { stage, reason, offending } => Some(
                RefusalBuilder::new(stage.code(), "bind", stage.detail())
                    .offending_opt(offending.clone())
                    .supplied(reason.clone())
                    .build(),
            ),
            Self::Container(_) => None,
        }
    }
}

impl std::fmt::Display for BundleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Refused { stage, reason, offending } => match offending {
                Some(node) => write!(f, "{}: {reason} (node `{node}`)", stage.detail()),
                None => write!(f, "{}: {reason}", stage.detail()),
            },
            Self::Container(error) => write!(f, "composition bundle container: {error}"),
        }
    }
}

impl std::error::Error for BundleError {}

impl From<IoError> for BundleError {
    fn from(error: IoError) -> Self {
        match error {
            IoError::TooLarge => {
                refused(BundleStage::Oversized, "the container exceeds a size bound", None)
            }
            other => Self::Container(Box::new(other)),
        }
    }
}

fn refused(stage: BundleStage, reason: &str, offending: Option<String>) -> BundleError {
    BundleError::Refused { stage, reason: reason.to_owned(), offending }
}

fn graph_error(reason: &str, offending: Option<String>) -> BundleError {
    refused(BundleStage::EdgeDigestMismatch, reason, offending)
}

fn chain_refusal(error: &ProvenanceChainError) -> BundleError {
    let offending = match error {
        ProvenanceChainError::DigestMismatch { link, .. } => Some(link.clone()),
        ProvenanceChainError::DuplicateLink(id) | ProvenanceChainError::UnknownLink(id) => {
            Some(id.clone())
        }
        ProvenanceChainError::UnresolvedParent { child, .. } => Some(child.clone()),
        ProvenanceChainError::InvalidLink | ProvenanceChainError::MissingStage(_) => None,
    };
    BundleError::Refused {
        stage: BundleStage::EdgeDigestMismatch,
        reason: format!("{error:?}"),
        offending,
    }
}

// ---------------------------------------------------------------------------
// Digests and graph derivation
// ---------------------------------------------------------------------------

/// How a node digest is spelled. Current seals sort inspected pairs by key and value bits.
/// Stored bundles sealed before that, or before framed requirements, still verify.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DigestMode {
    /// Reproduce the unframed `|` join of every reference requirement.
    legacy_requires: bool,
    /// Write inspected `(key, value)` pairs in canonical order.
    sort_inspected: bool,
}

/// New seals: framed requirements when a field contains `|`, inspected pairs order-free.
#[doc(hidden)]
pub const DIGEST_CURRENT: DigestMode = DigestMode { legacy_requires: false, sort_inspected: true };
/// Bundles sealed after framed requirements and before inspected pairs were sorted.
const DIGEST_UNSORTED: DigestMode = DigestMode { legacy_requires: false, sort_inspected: false };
/// Bundles sealed before reference requirements were framed.
const DIGEST_LEGACY: DigestMode = DigestMode { legacy_requires: true, sort_inspected: false };

fn canonicalize_inspected<K: Ord>(pairs: &mut Vec<(K, f64)>) {
    // A pair is its key and the bit pattern of its value, ordered by both, each pair once.
    let keyed = std::mem::take(pairs).into_iter().map(|(key, value)| (key, value.to_bits()));
    *pairs = antecedent_core::canonical_order::set(keyed.collect())
        .into_iter()
        .map(|(key, bits)| (key, f64::from_bits(bits)))
        .collect();
}

/// Digest of one node's own content (not of its upstream nodes).
/// One node's digest. A reference's required provider or data source is written in the v1
/// `|`-joined form when no field contains `|` (unchanged from earlier releases) and framed
/// otherwise; `legacy_requires` reproduces the v1 form for every node, to verify a stored
/// bundle sealed before the framed form. Inspected values are a map: current seals write
/// each pair with its value, in key order, so declaration order is not part of the digest.
#[doc(hidden)]
#[must_use]
pub fn node_digest(node: &BundleNode, mode: DigestMode) -> String {
    let mut hasher = CanonicalWriter::new("antecedent.composition_bundle.node.v1");
    hasher.text(&node.id).text(node.kind.as_str()).text(&node.identity);
    match &node.source {
        NodeSource::Embedded { bytes } => {
            hasher.text("embedded").text(&blake3_hex(bytes));
        }
        NodeSource::Reference { identity, requires } => {
            hasher.text("reference").text(identity);
            if mode.legacy_requires || requires.is_v1_plain() {
                hasher.text(&requires.canonical());
            } else {
                requires.write_v2(&mut hasher);
            }
            hasher.word(node.facts.len() as u64);
            for (key, value) in &node.facts {
                hasher.text(key).text(value);
            }
            let mut inspected: Vec<(&str, f64)> =
                node.inspected.iter().map(|(key, value)| (key.as_str(), *value)).collect();
            if mode.sort_inspected {
                canonicalize_inspected(&mut inspected);
            }
            hasher.word(inspected.len() as u64);
            for (key, value) in inspected {
                hasher.text(key).real(value);
            }
        }
    }
    hasher.finish_hex()
}

struct Derived {
    order: Vec<usize>,
    parents: Vec<Vec<usize>>,
    node_digests: Vec<String>,
    digests: Vec<String>,
    edges: Vec<BundleEdge>,
}

fn validate_nodes(nodes: &[BundleNode]) -> Result<HashMap<&str, usize>, BundleError> {
    let mut index = HashMap::with_capacity(nodes.len());
    for (position, node) in nodes.iter().enumerate() {
        if node.id.trim().is_empty() || node.identity.trim().is_empty() {
            return Err(graph_error("a node has a blank id or identity", Some(node.id.clone())));
        }
        if index.insert(node.id.as_str(), position).is_some() {
            return Err(graph_error("a node id is repeated", Some(node.id.clone())));
        }
    }
    Ok(index)
}

type Adjacency = (Vec<Vec<usize>>, Vec<Vec<usize>>);

fn adjacency(
    index: &HashMap<&str, usize>,
    deps: &BTreeSet<(String, String)>,
    count: usize,
) -> Result<Adjacency, BundleError> {
    let mut parents = vec![Vec::new(); count];
    let mut children = vec![Vec::new(); count];
    for (from, to) in deps {
        let (Some(&f), Some(&t)) = (index.get(from.as_str()), index.get(to.as_str())) else {
            return Err(graph_error("an edge names an unknown node", Some(from.clone())));
        };
        if f == t {
            return Err(graph_error("a node depends on itself", Some(from.clone())));
        }
        parents[t].push(f);
        children[f].push(t);
    }
    Ok((parents, children))
}

fn topological(parents: &[Vec<usize>], children: &[Vec<usize>]) -> Result<Vec<usize>, BundleError> {
    let mut indegree: Vec<usize> = parents.iter().map(Vec::len).collect();
    let mut ready: BTreeSet<usize> = indegree
        .iter()
        .enumerate()
        .filter(|(_, degree)| **degree == 0)
        .map(|(position, _)| position)
        .collect();
    let mut order = Vec::with_capacity(parents.len());
    while let Some(next) = ready.pop_first() {
        order.push(next);
        for &child in &children[next] {
            indegree[child] -= 1;
            if indegree[child] == 0 {
                ready.insert(child);
            }
        }
    }
    if order.len() != parents.len() {
        return Err(graph_error("the dependency graph has a cycle", None));
    }
    Ok(order)
}

/// Build the Merkle chain over the nodes in dependency order. With `declared`
/// edges, every dependent link states the digests it believes its parents have,
/// so a changed upstream refuses.
fn derive(
    nodes: &[BundleNode],
    deps: &BTreeSet<(String, String)>,
    declared: Option<&[BundleEdge]>,
    mode: DigestMode,
) -> Result<Derived, BundleError> {
    let index = validate_nodes(nodes)?;
    let (parents, children) = adjacency(&index, deps, nodes.len())?;
    let order = topological(&parents, &children)?;
    let declared_digests: Option<HashMap<(&str, &str), &str>> = declared.map(|edges| {
        edges
            .iter()
            .map(|e| ((e.from.as_str(), e.to.as_str()), e.upstream_digest.as_str()))
            .collect()
    });
    if let Some(edges) = declared
        && edges.len() != deps.len()
    {
        return Err(graph_error("an edge is repeated", None));
    }
    let node_digests: Vec<_> = nodes.iter().map(|node| node_digest(node, mode)).collect();
    let mut link_ids = vec![String::new(); nodes.len()];
    let mut links = Vec::with_capacity(nodes.len());
    for &position in &order {
        let node = &nodes[position];
        let link_id = format!("{}@{}", node.id, node_digests[position]);
        let parent_links: Vec<String> =
            parents[position].iter().map(|p| link_ids[*p].clone()).collect();
        let declared_parent_digests = match &declared_digests {
            Some(map) => {
                let mut digests = Vec::with_capacity(parents[position].len());
                for parent in &parents[position] {
                    let key = (nodes[*parent].id.as_str(), node.id.as_str());
                    let Some(digest) = map.get(&key) else {
                        return Err(graph_error(
                            "an edge digest is missing",
                            Some(node.id.clone()),
                        ));
                    };
                    digests.push((*digest).to_owned());
                }
                Some(digests)
            }
            None => None,
        };
        link_ids[position].clone_from(&link_id);
        links.push(CompositionLink {
            id: link_id,
            stage: node.kind.stage(),
            parents: parent_links,
            declared_parent_digests,
        });
    }
    let chain = ProvenanceChain::new(links).map_err(|e| chain_refusal(&e))?;
    let mut digests = Vec::with_capacity(nodes.len());
    for link_id in &link_ids {
        digests.push(chain.digest_of(link_id).map_err(|e| chain_refusal(&e))?.to_owned());
    }
    let edges = deps
        .iter()
        .map(|(from, to)| {
            let position = index[from.as_str()];
            BundleEdge {
                from: from.clone(),
                to: to.clone(),
                upstream_digest: digests[position].clone(),
            }
        })
        .collect();
    Ok(Derived { order, parents, node_digests, digests, edges })
}

fn bundle_identity(nodes: &[BundleNode], derived: &Derived) -> String {
    let mut hasher = CanonicalWriter::new("antecedent.composition_bundle.v1");
    hasher.word(nodes.len() as u64);
    for ((node, node_digest), chain_digest) in
        nodes.iter().zip(&derived.node_digests).zip(&derived.digests)
    {
        hasher.text(&node.id).text(node_digest).text(chain_digest);
    }
    hasher.word(derived.edges.len() as u64);
    for edge in &derived.edges {
        hasher.text(&edge.from).text(&edge.to).text(&edge.upstream_digest);
    }
    hasher.finish_hex()
}

fn embedded_section(id: &str) -> String {
    format!("embedded.{id}")
}

// ---------------------------------------------------------------------------
// The bundle
// ---------------------------------------------------------------------------

/// A bounded, versioned, BLAKE3-identified composed result.
#[derive(Clone, Debug, PartialEq)]
pub struct CompositionBundle {
    nodes: Vec<BundleNode>,
    edges: Vec<BundleEdge>,
    digests: Vec<String>,
    identity: String,
}

type PreparedNodes = (Vec<BundleNode>, BTreeSet<(String, String)>);

fn prepare(
    mut nodes: Vec<BundleNode>,
    dependencies: &[(String, String)],
    limits: &BundleLimits,
) -> Result<PreparedNodes, BundleError> {
    if nodes.len() > limits.max_nodes || dependencies.len() > limits.max_edges {
        return Err(refused(BundleStage::Oversized, "too many nodes or edges", None));
    }
    for node in &nodes {
        // The wire carries one identity for both the node and its reference.
        if let NodeSource::Reference { identity, .. } = &node.source
            && identity != &node.identity
        {
            return Err(graph_error("reference and node identities differ", Some(node.id.clone())));
        }
        if let NodeSource::Embedded { bytes } = &node.source
            && bytes.len() > limits.max_embedded_bytes
        {
            return Err(refused(
                BundleStage::Oversized,
                "an embedded artifact exceeds its bound",
                Some(node.id.clone()),
            ));
        }
    }
    for node in &mut nodes {
        if matches!(node.source, NodeSource::Embedded { .. }) {
            node.facts.clear();
            node.inspected.clear();
        }
    }
    nodes.sort_by(|a, b| a.id.cmp(&b.id));
    let deps: BTreeSet<(String, String)> = dependencies.iter().cloned().collect();
    if deps.len() != dependencies.len() {
        return Err(graph_error("an edge is repeated", None));
    }
    Ok((nodes, deps))
}

impl CompositionBundle {
    /// Reconstruct a bundle from its portable container, verifying its
    /// complete Merkle graph against an independently retained identity.
    /// Embedded node consumers run separately when the bundle is consumed.
    ///
    /// # Errors
    /// A malformed container, graph, edge digest or changed identity.
    pub fn from_bytes(
        bytes: &[u8],
        expected_identity: &str,
        limits: &BundleLimits,
    ) -> Result<Self, BundleError> {
        let decoded = decode(bytes, limits)?;
        let dependencies: Vec<_> =
            decoded.edges.iter().map(|edge| (edge.from.clone(), edge.to.clone())).collect();
        let (nodes, deps) = prepare(decoded.nodes, &dependencies, limits)?;
        for mode in [DIGEST_CURRENT, DIGEST_UNSORTED, DIGEST_LEGACY] {
            let bundle = Self::seal(nodes.clone(), &deps, mode)?;
            if bundle.edges == decoded.edges
                && bundle.identity == decoded.stored_identity
                && bundle.identity == expected_identity
            {
                return Ok(bundle);
            }
        }
        Err(refused(
            BundleStage::ExpectedIdentityMismatch,
            "the reconstructed bundle graph differs from the retained identity or edges",
            None,
        ))
    }

    /// [`Self::from_bytes`], admitting only the bundle the consumer retained: the bytes bind
    /// to `retained` ([`antecedent_io_core::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::from_bytes`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn from_bytes_expecting(
        bytes: &[u8],
        expected_identity: &str,
        limits: &BundleLimits,
        retained: &antecedent_io_core::RetainedArtifactIdentity,
    ) -> Result<Self, BundleError> {
        antecedent_io_core::load_expecting(bytes, retained, |bytes| {
            Self::from_bytes(bytes, expected_identity, limits)
        })
    }

    /// Build a bundle from nodes and dependencies `(upstream, dependent)`. Node
    /// and edge declaration order does not affect the identity, nor does the
    /// declaration order of a reference node's inspected values.
    ///
    /// # Errors
    /// A bound exceeded ([`BundleStage::Oversized`]); a mismatched reference identity, a blank or repeated node, a
    /// repeated or dangling edge, a self-dependency or a cycle
    /// ([`BundleStage::EdgeDigestMismatch`]).
    pub fn new(
        nodes: Vec<BundleNode>,
        dependencies: &[(String, String)],
        limits: &BundleLimits,
    ) -> Result<Self, BundleError> {
        let (nodes, deps) = prepare(nodes, dependencies, limits)?;
        Self::seal(nodes, &deps, DIGEST_CURRENT)
    }

    fn seal(
        mut nodes: Vec<BundleNode>,
        deps: &BTreeSet<(String, String)>,
        mode: DigestMode,
    ) -> Result<Self, BundleError> {
        if mode.sort_inspected {
            for node in &mut nodes {
                canonicalize_inspected(&mut node.inspected);
            }
        }
        let derived = derive(&nodes, deps, None, mode)?;
        let identity = bundle_identity(&nodes, &derived);
        Ok(Self { nodes, edges: derived.edges, digests: derived.digests, identity })
    }

    /// The bundle identity (lowercase hex), covering every node, edge and digest.
    #[must_use]
    pub fn identity(&self) -> &str {
        &self.identity
    }

    /// Nodes ordered by id.
    #[must_use]
    pub fn nodes(&self) -> &[BundleNode] {
        &self.nodes
    }

    /// Edges ordered by `(from, to)`, each with the upstream Merkle digest.
    #[must_use]
    pub fn edges(&self) -> &[BundleEdge] {
        &self.edges
    }

    /// Merkle digest of a node: it covers the node's content and the digest of
    /// every upstream node, so a changed upstream identity changes it.
    #[must_use]
    pub fn chain_digest(&self, id: &str) -> Option<&str> {
        let position = self.nodes.iter().position(|n| n.id == id)?;
        self.digests.get(position).map(String::as_str)
    }

    fn body(&self) -> BodyWire {
        BodyWire {
            version: BUNDLE_VERSION,
            nodes: self.nodes.iter().map(node_to_wire).collect(),
            edges: self
                .edges
                .iter()
                .map(|e| EdgeWire {
                    from: e.from.clone(),
                    to: e.to.clone(),
                    upstream_digest: e.upstream_digest.clone(),
                })
                .collect(),
            identity: self.identity.clone(),
        }
    }

    /// Serialize through the checksummed container: one body section plus one
    /// section per embedded node.
    ///
    /// # Errors
    /// A blank artifact id, a CBOR failure or a result over the bound refuses.
    pub fn to_bytes(
        &self,
        artifact_id: &str,
        limits: &BundleLimits,
    ) -> Result<Vec<u8>, BundleError> {
        if artifact_id.trim().is_empty() {
            return Err(IoError::Convert("missing artifact id".into()).into());
        }
        let body = to_cbor(&self.body())?;
        let embedded: Vec<(String, &[u8])> = self
            .nodes
            .iter()
            .filter_map(|node| match &node.source {
                NodeSource::Embedded { bytes } => {
                    Some((embedded_section(&node.id), bytes.as_slice()))
                }
                NodeSource::Reference { .. } => None,
            })
            .collect();
        let mut sections = Vec::with_capacity(1 + embedded.len());
        sections.push(antecedent_io_core::OutSection {
            id: BODY_SECTION,
            content_type: antecedent_io_core::CONTENT_CBOR,
            bytes: &body,
        });
        for (id, bytes) in &embedded {
            sections.push(antecedent_io_core::OutSection {
                id,
                content_type: antecedent_io_core::CONTENT_BYTES,
                bytes,
            });
        }
        antecedent_io_core::encode_container(
            &antecedent_io_core::ArtifactContainer {
                kind: BUNDLE_KIND,
                note: "composition_bundle",
                max_bytes: Some(limits.max_bundle_bytes),
                artifact_id,
                library_version: env!("CARGO_PKG_VERSION"),
            },
            &sections,
        )
        .map_err(|error| match error {
            antecedent_io_core::CodecError::FileTooLarge => {
                refused(BundleStage::Oversized, "the bundle exceeds its bound", None)
            }
            other => other.into_io("not a composition bundle").into(),
        })
    }
}

// ---------------------------------------------------------------------------
// Wire
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct NodeWire {
    id: String,
    kind: String,
    identity: String,
    embedded: bool,
    #[serde(default)]
    requires: Option<ProviderOrData>,
    #[serde(default)]
    facts: BTreeMap<String, String>,
    #[serde(default)]
    inspected: Vec<(String, f64)>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct EdgeWire {
    from: String,
    to: String,
    upstream_digest: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct BodyWire {
    version: u16,
    nodes: Vec<NodeWire>,
    edges: Vec<EdgeWire>,
    identity: String,
}

fn node_to_wire(node: &BundleNode) -> NodeWire {
    let (embedded, requires) = match &node.source {
        NodeSource::Embedded { .. } => (true, None),
        NodeSource::Reference { requires, .. } => (false, Some(requires.clone())),
    };
    NodeWire {
        id: node.id.clone(),
        kind: node.kind.as_str().to_owned(),
        identity: node.identity.clone(),
        embedded,
        requires,
        facts: node.facts.clone(),
        inspected: node.inspected.clone(),
    }
}

struct Decoded {
    nodes: Vec<BundleNode>,
    edges: Vec<BundleEdge>,
    stored_identity: String,
}

fn node_from_wire(
    wire: NodeWire,
    reader: &mut ArtifactReader<std::io::Cursor<&[u8]>>,
    limits: &BundleLimits,
) -> Result<BundleNode, BundleError> {
    let Some(kind) = NodeKind::from_name(&wire.kind) else {
        return Err(refused(
            BundleStage::UnknownNodeKind,
            "the node kind is not known",
            Some(wire.id),
        ));
    };
    if wire.embedded {
        let section = embedded_section(&wire.id);
        let declared = reader.manifest().sections.iter().find(|s| s.id == section);
        match declared {
            Some(descriptor) if descriptor.uncompressed_size > limits.max_embedded_bytes as u64 => {
                return Err(refused(
                    BundleStage::Oversized,
                    "an embedded artifact exceeds its bound",
                    Some(wire.id),
                ));
            }
            Some(_) => {}
            None => {
                return Err(graph_error("an embedded node has no content section", Some(wire.id)));
            }
        }
        let bytes = reader.load_section(&section)?.as_bytes().to_vec();
        return Ok(BundleNode {
            id: wire.id,
            kind,
            identity: wire.identity,
            source: NodeSource::Embedded { bytes },
            facts: BTreeMap::new(),
            inspected: Vec::new(),
        });
    }
    let Some(requires) = wire.requires else {
        return Err(graph_error("a reference node states no requirement", Some(wire.id)));
    };
    Ok(BundleNode {
        id: wire.id,
        kind,
        source: NodeSource::Reference { identity: wire.identity.clone(), requires },
        identity: wire.identity,
        facts: wire.facts,
        inspected: wire.inspected,
    })
}

fn decode(bytes: &[u8], limits: &BundleLimits) -> Result<Decoded, BundleError> {
    if bytes.len() > limits.max_bundle_bytes {
        return Err(refused(BundleStage::Oversized, "the bundle exceeds its bound", None));
    }
    let mut reader = ArtifactReader::open_seek(std::io::Cursor::new(bytes))?;
    if reader.manifest().artifact_kind != ArtifactKind::Other(BUNDLE_KIND.into()) {
        return Err(IoError::Convert("not a composition bundle".into()).into());
    }
    let body_size = reader
        .manifest()
        .sections
        .iter()
        .find(|s| s.id == BODY_SECTION)
        .map(|s| s.uncompressed_size)
        .ok_or_else(|| IoError::Convert("composition bundle has no body".into()))?;
    if body_size > limits.max_bundle_bytes as u64 {
        return Err(refused(BundleStage::Oversized, "the bundle body exceeds its bound", None));
    }
    let body_bytes = reader.load_section(BODY_SECTION)?.as_bytes().to_vec();
    let body: BodyWire = antecedent_io_core::decode_with_version(&body_bytes, |version: u16| {
        if version == BUNDLE_VERSION {
            Ok(())
        } else {
            Err(refused(
                BundleStage::IncompatibleVersion,
                "the bundle body version is not supported",
                None,
            ))
        }
    })?;
    if body.nodes.len() > limits.max_nodes || body.edges.len() > limits.max_edges {
        return Err(refused(BundleStage::Oversized, "too many nodes or edges", None));
    }
    let embedded = body.nodes.iter().filter(|n| n.embedded).count();
    if reader.manifest().sections.len() != embedded + 1 {
        return Err(IoError::Convert("composition bundle has unexpected sections".into()).into());
    }
    let mut nodes = Vec::with_capacity(body.nodes.len());
    for wire in body.nodes {
        nodes.push(node_from_wire(wire, &mut reader, limits)?);
    }
    nodes.sort_by(|a, b| a.id.cmp(&b.id));
    let edges = body
        .edges
        .into_iter()
        .map(|e| BundleEdge { from: e.from, to: e.to, upstream_digest: e.upstream_digest })
        .collect();
    Ok(Decoded { nodes, edges, stored_identity: body.identity })
}

// ---------------------------------------------------------------------------
// Verification
// ---------------------------------------------------------------------------

/// A verified upstream node handed to a [`NodeVerifier`].
#[derive(Clone, Copy, Debug)]
pub struct UpstreamNode<'a> {
    /// Node id.
    pub id: &'a str,
    /// Node kind.
    pub kind: NodeKind,
    /// Declared identity of the node's artifact.
    pub identity: &'a str,
    /// Effective facts: verified ones for a verified node, declared ones for a
    /// reference.
    pub facts: &'a BTreeMap<String, String>,
    /// Values read by an embedded verifier. References do not supply verified values.
    pub values: &'a [(String, f64)],
}

/// What a verifier established about an embedded artifact.
#[derive(Clone, Debug, PartialEq)]
pub struct VerifiedNode {
    /// The artifact's identity, recomputed from its decoded content.
    pub identity: String,
    /// Facts the bundle cross-checks across edges (see the `FACT_*` keys).
    pub facts: BTreeMap<String, String>,
    /// Named numbers read from the decoded artifact.
    pub values: Vec<(String, f64)>,
}

/// Why a verifier refused an embedded artifact.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NodeFailure {
    /// Failed stage.
    pub stage: BundleStage,
    /// What failed.
    pub reason: String,
}

/// Decodes and verifies embedded artifacts of one [`NodeKind`] through that
/// artifact's own consumer.
pub trait NodeVerifier {
    /// The node kind this verifier handles.
    fn kind(&self) -> NodeKind;

    /// Decode `bytes` independently and recompute the artifact's identity.
    /// `upstream` lists the node's verified or declared upstream nodes.
    fn verify(
        &self,
        node_id: &str,
        bytes: &[u8],
        upstream: &[UpstreamNode<'_>],
    ) -> Result<VerifiedNode, NodeFailure>;
}

/// A provider the consumer supplies at an exact request.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SuppliedProvider {
    /// Provider service identity.
    pub provider_id: String,
    /// Provider input or model snapshot.
    pub snapshot_id: String,
    /// Fingerprint of the request the provider will answer.
    pub request_fingerprint: String,
}

/// A data snapshot the consumer supplies.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SuppliedData {
    /// Snapshot identity.
    pub snapshot_id: String,
    /// Digest of the supplied content.
    pub digest: String,
}

/// Providers and data the consumer can supply to resolve reference nodes.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SuppliedSources {
    /// Supplied providers.
    pub providers: Vec<SuppliedProvider>,
    /// Supplied data snapshots.
    pub data: Vec<SuppliedData>,
    /// Producer artifacts whose existing identity binds a catalog-role reference.
    pub producers: Vec<SuppliedProducer>,
}

/// A producer artifact supplied for a catalog role.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SuppliedProducer {
    /// Catalog role (`propagation`, `ledger`, `composed_model`, `measurement`,
    /// `discovery`, or `reliability`).
    pub role: String,
    /// Producer artifact bytes.
    pub bytes: Vec<u8>,
}

impl SuppliedSources {
    /// Add a provider.
    #[must_use]
    pub fn with_provider(
        mut self,
        provider_id: &str,
        snapshot_id: &str,
        request_fingerprint: &str,
    ) -> Self {
        self.providers.push(SuppliedProvider {
            provider_id: provider_id.to_owned(),
            snapshot_id: snapshot_id.to_owned(),
            request_fingerprint: request_fingerprint.to_owned(),
        });
        self
    }

    /// Add a data snapshot.
    #[must_use]
    pub fn with_data(mut self, snapshot_id: &str, digest: &str) -> Self {
        self.data
            .push(SuppliedData { snapshot_id: snapshot_id.to_owned(), digest: digest.to_owned() });
        self
    }

    /// Add a producer artifact for a catalog role.
    #[must_use]
    pub fn with_producer(mut self, role: &str, bytes: Vec<u8>) -> Self {
        self.producers.push(SuppliedProducer { role: role.to_owned(), bytes });
        self
    }

    fn check_producer(&self, role: &str, expected: &str) -> (ProducerCheck, Option<&[u8]>) {
        let mut outcome = ProducerCheck::Missing;
        for producer in self.producers.iter().filter(|producer| producer.role == role) {
            let check = check_producer(role, expected, Some(&producer.bytes));
            match check {
                ProducerCheck::Match => return (check, Some(&producer.bytes)),
                ProducerCheck::Refused { stage: BundleStage::TamperedQuantity, .. } => {
                    outcome = check;
                }
                _ if outcome == ProducerCheck::Missing => outcome = check,
                _ => {}
            }
        }
        (outcome, None)
    }
}

/// Outcome of consuming one node.
#[derive(Clone, Debug, PartialEq)]
pub enum NodeStatus {
    /// An embedded artifact decoded and recomputed to its declared identity, or a
    /// reference matched a supplied source. A resolved reference is never claimed
    /// replayed.
    Verified,
    /// A reference whose provider or data source was not supplied.
    ReferenceUnresolved {
        /// What must be supplied.
        requires: ProviderOrData,
    },
    /// Verification failed.
    Failed {
        /// Failed stage.
        stage: BundleStage,
        /// What failed.
        reason: String,
    },
}

/// The claim a decision result carries, derived from its ancestors (never read
/// from the bytes).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ClaimLabel {
    /// The decision rests on an external mean only; exported as a point-only
    /// attested result.
    PointOnlyAttested,
    /// The decision rests on aligned joint draws.
    JointDraw,
}

impl ClaimLabel {
    /// Stable wire label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PointOnlyAttested => "point_only_attested",
            Self::JointDraw => "joint_draw",
        }
    }
}

/// One consumed node.
#[derive(Clone, Debug, PartialEq)]
pub struct ConsumedNode {
    /// Node id.
    pub id: String,
    /// Node kind.
    pub kind: NodeKind,
    /// Declared identity.
    pub identity: String,
    /// Recomputed Merkle digest.
    pub chain_digest: String,
    /// Verification outcome.
    pub status: NodeStatus,
    /// Effective facts (verified for a verified embedded node, else declared).
    pub facts: BTreeMap<String, String>,
    /// Numbers read from a verified embedded artifact.
    pub values: Vec<(String, f64)>,
    /// Declared, unverified values of a reference node.
    pub inspected: Vec<(String, f64)>,
    /// Claim label of a decision result that did not fail.
    pub claim_label: Option<ClaimLabel>,
}

/// A consumed bundle: every node's status, with inspected results preserved.
#[derive(Clone, Debug, PartialEq)]
pub struct ConsumedBundle {
    identity: String,
    nodes: Vec<ConsumedNode>,
    edges: Vec<BundleEdge>,
    // Runtime receipt only: encoded bundles and their canonical identities do not
    // contain this set. Resolved references have no embedded consumer to replay.
    replayed: BTreeSet<String>,
}

impl ConsumedBundle {
    /// The recomputed bundle identity.
    #[must_use]
    pub fn identity(&self) -> &str {
        &self.identity
    }

    /// Nodes ordered by id.
    #[must_use]
    pub fn nodes(&self) -> &[ConsumedNode] {
        &self.nodes
    }

    /// Edges with their recomputed upstream digests.
    #[must_use]
    pub fn edges(&self) -> &[BundleEdge] {
        &self.edges
    }

    /// One node by id.
    #[must_use]
    pub fn node(&self, id: &str) -> Option<&ConsumedNode> {
        self.nodes.iter().find(|n| n.id == id)
    }

    /// A number read from a node that verified; `None` for any other node.
    #[must_use]
    pub fn value(&self, id: &str, key: &str) -> Option<f64> {
        let node = self.node(id)?;
        if node.status != NodeStatus::Verified {
            return None;
        }
        node.values.iter().find(|(k, _)| k == key).map(|(_, v)| *v)
    }

    /// Whether every node verified.
    #[must_use]
    pub fn all_verified(&self) -> bool {
        self.nodes.iter().all(|n| n.status == NodeStatus::Verified)
    }

    /// Whether an embedded node passed its own independent artifact consumer.
    ///
    /// A supplied reference can verify its binding without replaying an artifact.
    /// Replay here concerns the represented artifact, not refitting its source model
    /// or regenerating observations or draws that the artifact carries as inputs.
    #[must_use]
    pub fn node_replayed(&self, id: &str) -> bool {
        self.replayed.contains(id)
    }

    /// Whether every node passed an embedded artifact consumer, with no reference.
    #[must_use]
    pub fn all_replayed(&self) -> bool {
        self.replayed.len() == self.nodes.len()
    }

    /// Require every node to have verified.
    ///
    /// # Errors
    /// The first failed node refuses at its stage; the first unresolved
    /// reference refuses as [`BundleStage::CallbackUnavailable`].
    pub fn require_verified(&self) -> Result<(), BundleError> {
        for node in &self.nodes {
            match &node.status {
                NodeStatus::Verified => {}
                NodeStatus::Failed { stage, reason } => {
                    return Err(BundleError::Refused {
                        stage: *stage,
                        reason: reason.clone(),
                        offending: Some(node.id.clone()),
                    });
                }
                NodeStatus::ReferenceUnresolved { .. } => {
                    return Err(refused(
                        BundleStage::CallbackUnavailable,
                        "a node needs a provider or data source that was not supplied",
                        Some(node.id.clone()),
                    ));
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct NodeState {
    status: NodeStatus,
    facts: BTreeMap<String, String>,
    values: Vec<(String, f64)>,
    label: Option<ClaimLabel>,
}

impl NodeState {
    fn failed(stage: BundleStage, reason: String) -> Self {
        Self {
            status: NodeStatus::Failed { stage, reason },
            facts: BTreeMap::new(),
            values: Vec::new(),
            label: None,
        }
    }

    fn is_failed(&self) -> bool {
        matches!(self.status, NodeStatus::Failed { .. })
    }
}

fn resolve_reference(
    node: &BundleNode,
    requires: &ProviderOrData,
    supplied: &SuppliedSources,
) -> NodeState {
    let status = match requires {
        ProviderOrData::Provider { provider_id, snapshot_id, request_fingerprint } => {
            let found = supplied
                .providers
                .iter()
                .find(|p| &p.provider_id == provider_id && &p.snapshot_id == snapshot_id);
            match found {
                None => NodeStatus::ReferenceUnresolved { requires: requires.clone() },
                Some(p) if &p.request_fingerprint == request_fingerprint => NodeStatus::Verified,
                Some(_) => NodeStatus::Failed {
                    stage: BundleStage::ProviderRequestChanged,
                    reason: "the supplied provider answers a different request".to_owned(),
                },
            }
        }
        ProviderOrData::Data { snapshot_id, digest } => {
            match supplied.data.iter().find(|d| &d.snapshot_id == snapshot_id) {
                None => NodeStatus::ReferenceUnresolved { requires: requires.clone() },
                Some(d) if &d.digest == digest => NodeStatus::Verified,
                Some(_) => NodeStatus::Failed {
                    stage: BundleStage::GraphOrSnapshotMismatch,
                    reason: "the supplied data differs from the referenced snapshot".to_owned(),
                },
            }
        }
    };
    if let NodeStatus::Failed { stage, reason } = status {
        return NodeState::failed(stage, reason);
    }
    NodeState { status, facts: node.facts.clone(), values: Vec::new(), label: None }
}

fn verify_embedded(
    node: &BundleNode,
    bytes: &[u8],
    upstream: &[UpstreamNode<'_>],
    verifiers: &[Box<dyn NodeVerifier>],
) -> NodeState {
    let Some(verifier) = verifiers.iter().find(|v| v.kind() == node.kind) else {
        return NodeState::failed(
            BundleStage::UnknownNodeKind,
            format!("no verifier is registered for kind `{}`", node.kind.as_str()),
        );
    };
    match verifier.verify(&node.id, bytes, upstream) {
        Err(failure) => NodeState::failed(failure.stage, failure.reason),
        Ok(verified) if verified.identity != node.identity => NodeState::failed(
            node.kind.identity_mismatch_stage(),
            "the artifact's recomputed identity differs from the declared one".to_owned(),
        ),
        Ok(verified) => NodeState {
            status: NodeStatus::Verified,
            facts: verified.facts,
            values: verified.values,
            label: None,
        },
    }
}

fn find_conflict(
    node: &BundleNode,
    facts: &BTreeMap<String, String>,
    upstream: &[UpstreamNode<'_>],
) -> Option<(BundleStage, String)> {
    for up in upstream {
        for (key, stage) in BINDING_FACTS {
            // A verified bridge image binds its exact input and publishes new output coordinates.
            if key == FACT_QUANTITY_DIGEST
                && node.kind == NodeKind::ScientificBridgeImage
                && matches!(node.source, NodeSource::Embedded { .. })
                && facts.get("image_source").is_some_and(|source| source == up.identity)
            {
                continue;
            }
            if let (Some(a), Some(b)) = (up.facts.get(key), facts.get(key))
                && a != b
            {
                return Some((stage, format!("`{key}` differs from upstream node `{}`", up.id)));
            }
        }
        if let (Some(required), Some(law)) = (facts.get(FACT_REQUIRES_LAW), up.facts.get(FACT_LAW))
            && required != law
        {
            return Some((
                BundleStage::UnsupportedLaw,
                format!("upstream node `{}` supplies `{law}`, not `{required}`", up.id),
            ));
        }
    }
    None
}

fn claim_label(
    position: usize,
    parents: &[Vec<usize>],
    states: &[NodeState],
) -> Option<ClaimLabel> {
    let mut seen = vec![false; states.len()];
    let mut stack: Vec<usize> = parents[position].clone();
    let (mut mean_only, mut joint) = (false, false);
    while let Some(next) = stack.pop() {
        if seen[next] {
            continue;
        }
        seen[next] = true;
        stack.extend(parents[next].iter().copied());
        if states[next].is_failed() {
            continue;
        }
        match states[next].facts.get(FACT_LAW).map(String::as_str) {
            Some(LAW_MEAN_ONLY) => mean_only = true,
            Some(LAW_JOINT) => joint = true,
            _ => {}
        }
    }
    if mean_only {
        Some(ClaimLabel::PointOnlyAttested)
    } else if joint {
        Some(ClaimLabel::JointDraw)
    } else {
        None
    }
}

/// Consumes bundles, decoding embedded artifacts through the verifiers
/// registered per node kind.
#[derive(Default)]
pub struct BundleConsumer {
    verifiers: Vec<Box<dyn NodeVerifier>>,
}

impl BundleConsumer {
    /// A consumer with no verifiers: every embedded node fails as
    /// [`BundleStage::UnknownNodeKind`] until its kind is registered.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Register the verifier of one node kind (a later registration of the same
    /// kind is ignored: the first one wins).
    #[must_use]
    pub fn register(mut self, verifier: Box<dyn NodeVerifier>) -> Self {
        if !self.verifiers.iter().any(|v| v.kind() == verifier.kind()) {
            self.verifiers.push(verifier);
        }
        self
    }

    /// Consume a bundle: verify the container, recompute every node and edge
    /// digest, require the retained identity, then verify each node.
    ///
    /// # Errors
    /// An oversized or corrupt container, an unsupported version, an unknown node
    /// kind, an edge digest that differs from its recomputation, or an identity
    /// different from `expected_identity` refuses. A node-level failure does not
    /// refuse the bundle; it is reported on that node.
    pub fn consume(
        &self,
        bytes: &[u8],
        limits: &BundleLimits,
        expected_identity: &str,
        supplied: &SuppliedSources,
    ) -> Result<ConsumedBundle, BundleError> {
        let mut decoded = decode(bytes, limits)?;
        let deps: BTreeSet<(String, String)> =
            decoded.edges.iter().map(|e| (e.from.clone(), e.to.clone())).collect();
        let attempt = |mode: DigestMode| {
            derive(&decoded.nodes, &deps, Some(&decoded.edges), mode).map(|derived| {
                let identity = bundle_identity(&decoded.nodes, &derived);
                (derived, identity, mode)
            })
        };
        // Current seals sort inspected pairs. Older seals verify under the spelling they used:
        // unsorted inspected pairs, then the unframed requirement join.
        let mut derived_identity = attempt(DIGEST_CURRENT);
        for mode in [DIGEST_UNSORTED, DIGEST_LEGACY] {
            if matches!(&derived_identity, Ok((_, identity, _)) if *identity == decoded.stored_identity)
            {
                break;
            }
            let older = attempt(mode);
            if matches!(&older, Ok((_, identity, _)) if *identity == decoded.stored_identity) {
                derived_identity = older;
            }
        }
        let (derived, identity, mode) = derived_identity?;
        if identity != decoded.stored_identity || identity != expected_identity {
            return Err(refused(
                BundleStage::ExpectedIdentityMismatch,
                "the bundle identity differs from the consumer's retained identity",
                None,
            ));
        }
        if mode.sort_inspected {
            for node in &mut decoded.nodes {
                canonicalize_inspected(&mut node.inspected);
            }
        }
        let states = self.evaluate(&decoded.nodes, &derived, supplied);
        let replayed = decoded
            .nodes
            .iter()
            .zip(&states)
            .filter(|(node, state)| {
                matches!(node.source, NodeSource::Embedded { .. })
                    && state.status == NodeStatus::Verified
            })
            .map(|(node, _)| node.id.clone())
            .collect();
        let nodes = decoded
            .nodes
            .iter()
            .zip(states)
            .zip(&derived.digests)
            .map(|((node, state), digest)| ConsumedNode {
                id: node.id.clone(),
                kind: node.kind,
                identity: node.identity.clone(),
                chain_digest: digest.clone(),
                status: state.status,
                facts: state.facts,
                values: state.values,
                inspected: node.inspected.clone(),
                claim_label: state.label,
            })
            .collect();
        Ok(ConsumedBundle { identity, nodes, edges: derived.edges, replayed })
    }

    /// [`Self::consume`], admitting only the bundle the consumer retained: the bytes bind to
    /// `retained` ([`antecedent_io_core::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::consume`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn consume_expecting(
        &self,
        bytes: &[u8],
        limits: &BundleLimits,
        expected_identity: &str,
        supplied: &SuppliedSources,
        retained: &antecedent_io_core::RetainedArtifactIdentity,
    ) -> Result<ConsumedBundle, BundleError> {
        antecedent_io_core::load_expecting(bytes, retained, |bytes| {
            self.consume(bytes, limits, expected_identity, supplied)
        })
    }

    fn evaluate(
        &self,
        nodes: &[BundleNode],
        derived: &Derived,
        supplied: &SuppliedSources,
    ) -> Vec<NodeState> {
        let placeholder =
            NodeState::failed(BundleStage::EdgeDigestMismatch, "node was not evaluated".to_owned());
        let mut states = vec![placeholder; nodes.len()];
        let verify_ledger_references =
            self.verifiers.iter().any(|verifier| verifier.kind() == NodeKind::EvidenceLedger);
        for &position in &derived.order {
            let state = {
                let node = &nodes[position];
                if node.kind == NodeKind::ScientificBridgeImage
                    && derived.parents[position]
                        .iter()
                        .any(|&parent| !matches!(states[parent].status, NodeStatus::Verified))
                {
                    states[position] = NodeState::failed(
                        BundleStage::SwappedEvidence,
                        "the declared bridge image source could not be verified".into(),
                    );
                    continue;
                }
                let upstream: Vec<UpstreamNode<'_>> = derived.parents[position]
                    .iter()
                    .filter(|p| !states[**p].is_failed())
                    .filter(|&&parent| {
                        ledger_parent_checked(
                            node,
                            &nodes[parent],
                            &states[parent],
                            verify_ledger_references,
                        )
                    })
                    .map(|&p| UpstreamNode {
                        id: &nodes[p].id,
                        kind: nodes[p].kind,
                        identity: &nodes[p].identity,
                        facts: &states[p].facts,
                        values: &states[p].values,
                    })
                    .collect();
                let mut state = match &node.source {
                    NodeSource::Embedded { bytes } => {
                        verify_embedded(node, bytes, &upstream, &self.verifiers)
                    }
                    NodeSource::Reference { requires, .. } => {
                        if let Some(role) = node.facts.get(CATALOG_ROLE_FACT) {
                            match supplied.check_producer(role, &node.identity) {
                                (ProducerCheck::Match, Some(bytes))
                                    if node.kind == NodeKind::EvidenceLedger
                                        && role == antecedent_io_core::catalog_role::LEDGER
                                        && verify_ledger_references =>
                                {
                                    verify_embedded(node, bytes, &upstream, &self.verifiers)
                                }
                                (ProducerCheck::Match, _) => NodeState {
                                    status: NodeStatus::Verified,
                                    facts: node.facts.clone(),
                                    values: Vec::new(),
                                    label: None,
                                },
                                (ProducerCheck::Missing, _) => NodeState {
                                    status: NodeStatus::ReferenceUnresolved {
                                        requires: requires.clone(),
                                    },
                                    facts: node.facts.clone(),
                                    values: Vec::new(),
                                    label: None,
                                },
                                (ProducerCheck::Refused { stage, reason }, _) => {
                                    NodeState::failed(stage, reason)
                                }
                            }
                        } else {
                            resolve_reference(node, requires, supplied)
                        }
                    }
                };
                if !state.is_failed()
                    && let Some((stage, reason)) = find_conflict(node, &state.facts, &upstream)
                {
                    state = NodeState::failed(stage, reason);
                }
                state
            };
            states[position] = state;
        }
        for position in 0..nodes.len() {
            if nodes[position].kind == NodeKind::DecisionResult && !states[position].is_failed() {
                let label = claim_label(position, &derived.parents, &states);
                states[position].label = label;
            }
        }
        states
    }
}

fn ledger_parent_checked(
    node: &BundleNode,
    parent: &BundleNode,
    state: &NodeState,
    verify_ledger_references: bool,
) -> bool {
    // A reference's declared facts are no evidence of a live synthesis. A matched
    // catalog ledger is the one reference whose facts the ledger verifier derived.
    node.kind != NodeKind::LedgerPooledResult
        || parent.kind != NodeKind::EvidenceLedger
        || matches!(parent.source, NodeSource::Embedded { .. })
        || (verify_ledger_references
            && state.status == NodeStatus::Verified
            && parent.facts.get(CATALOG_ROLE_FACT).map(String::as_str)
                == Some(antecedent_io_core::catalog_role::LEDGER))
}

#[cfg(test)]
mod replay_receipt_tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct EmbeddedVerifier(Arc<AtomicUsize>);

    impl NodeVerifier for EmbeddedVerifier {
        fn kind(&self) -> NodeKind {
            NodeKind::Distribution
        }

        fn verify(
            &self,
            _node_id: &str,
            bytes: &[u8],
            _upstream: &[UpstreamNode<'_>],
        ) -> Result<VerifiedNode, NodeFailure> {
            self.0.fetch_add(1, Ordering::Relaxed);
            if bytes != b"verified embedded" {
                return Err(NodeFailure {
                    stage: BundleStage::TamperedQuantity,
                    reason: "the represented embedded input changed".to_owned(),
                });
            }
            Ok(VerifiedNode {
                identity: "embedded-identity".to_owned(),
                facts: BTreeMap::new(),
                values: vec![("mean".to_owned(), 3.0)],
            })
        }
    }

    fn bundle(embedded: &[u8], reference: bool) -> CompositionBundle {
        let mut nodes = vec![BundleNode::embedded(
            "embedded",
            NodeKind::Distribution,
            "embedded-identity",
            embedded.to_vec(),
        )];
        if reference {
            nodes.push(BundleNode::reference(
                "provider",
                NodeKind::ExternalClaim,
                "provider-identity",
                ProviderOrData::Provider {
                    provider_id: "service".to_owned(),
                    snapshot_id: "snapshot".to_owned(),
                    request_fingerprint: "request".to_owned(),
                },
            ));
        }
        CompositionBundle::new(nodes, &[], &BundleLimits::default()).unwrap()
    }

    #[test]
    fn a_resolved_reference_verifies_without_becoming_a_replayed_artifact() {
        let calls = Arc::new(AtomicUsize::new(0));
        let consumer =
            BundleConsumer::new().register(Box::new(EmbeddedVerifier(Arc::clone(&calls))));
        let bundle = bundle(b"verified embedded", true);
        let limits = BundleLimits::default();
        let bytes = bundle.to_bytes("receipt", &limits).unwrap();
        let unresolved = consumer
            .consume(&bytes, &limits, bundle.identity(), &SuppliedSources::default())
            .unwrap();
        assert!(unresolved.node_replayed("embedded"));
        assert!(!unresolved.node_replayed("provider"));
        assert!(!unresolved.all_verified());
        assert!(!unresolved.all_replayed());
        // Supplying provider metadata cannot call it: this structure contains
        // identities only, and only the embedded artifact's verifier executes.
        let supplied = SuppliedSources::default().with_provider("service", "snapshot", "request");
        let resolved = consumer.consume(&bytes, &limits, bundle.identity(), &supplied).unwrap();
        assert!(resolved.all_verified());
        assert!(!resolved.all_replayed());
        assert!(resolved.node_replayed("embedded"));
        assert!(!resolved.node_replayed("provider"));
        assert!(!resolved.node_replayed("unknown"));
        assert_eq!(resolved.value("embedded", "mean").map(f64::to_bits), Some(3.0_f64.to_bits()));
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn only_successful_embedded_consumption_issues_a_replay_receipt() {
        let calls = Arc::new(AtomicUsize::new(0));
        let consumer =
            BundleConsumer::new().register(Box::new(EmbeddedVerifier(Arc::clone(&calls))));
        let limits = BundleLimits::default();
        let supplied = SuppliedSources::default();
        let original = bundle(b"verified embedded", false);
        let bytes = original.to_bytes("receipt", &limits).unwrap();
        let accepted = consumer.consume(&bytes, &limits, original.identity(), &supplied).unwrap();
        assert!(accepted.all_verified());
        assert!(accepted.all_replayed());
        assert_eq!(bytes, original.to_bytes("receipt", &limits).unwrap());
        assert_eq!(accepted.identity(), original.identity());
        let mut corrupt = bytes;
        *corrupt.last_mut().unwrap() ^= 1;
        assert!(consumer.consume(&corrupt, &limits, original.identity(), &supplied).is_err());
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        let changed = bundle(b"mutated embedded", false);
        let resealed = changed.to_bytes("receipt", &limits).unwrap();
        let refused = consumer.consume(&resealed, &limits, changed.identity(), &supplied).unwrap();
        assert!(matches!(refused.node("embedded").unwrap().status, NodeStatus::Failed { .. }));
        assert!(!refused.node_replayed("embedded"));
        assert!(!refused.all_verified());
        assert!(!refused.all_replayed());
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn composition_bundle_expecting_binds_the_retained_bytes() {
        use crate::retained_test_support::{other_artifact, refused_as_not_retained, same_outcome};
        let calls = Arc::new(AtomicUsize::new(0));
        let consumer =
            BundleConsumer::new().register(Box::new(EmbeddedVerifier(Arc::clone(&calls))));
        let limits = BundleLimits::default();
        let supplied = SuppliedSources::default();
        let original = bundle(b"verified embedded", false);
        let bytes = original.to_bytes("receipt", &limits).unwrap();
        let retained = antecedent_io_core::RetainedArtifactIdentity::of_bytes(&bytes);
        let identity = original.identity();

        let bound = CompositionBundle::from_bytes_expecting(&bytes, identity, &limits, &retained);
        same_outcome(&CompositionBundle::from_bytes(&bytes, identity, &limits), &bound);
        assert_eq!(bound.unwrap().identity(), identity);
        refused_as_not_retained(&CompositionBundle::from_bytes_expecting(
            &bytes,
            identity,
            &limits,
            &other_artifact(),
        ));

        let bound = consumer.consume_expecting(&bytes, &limits, identity, &supplied, &retained);
        same_outcome(&consumer.consume(&bytes, &limits, identity, &supplied), &bound);
        assert!(bound.unwrap().all_verified());
        let before = calls.load(Ordering::Relaxed);
        refused_as_not_retained(&consumer.consume_expecting(
            &bytes,
            &limits,
            identity,
            &supplied,
            &other_artifact(),
        ));
        assert_eq!(calls.load(Ordering::Relaxed), before, "refused bytes reached a verifier");
    }
}

#[cfg(test)]
mod node_digest_tests {
    use super::*;

    fn reference(provider_id: &str, snapshot_id: &str) -> BundleNode {
        BundleNode::reference(
            "claim",
            NodeKind::ExternalClaim,
            "identity",
            ProviderOrData::Provider {
                provider_id: provider_id.into(),
                snapshot_id: snapshot_id.into(),
                request_fingerprint: "request".into(),
            },
        )
    }

    #[test]
    fn provider_request_fingerprint_remains_a_framed_role() {
        let node = |provider: &str, snapshot: &str, request: &str| {
            BundleNode::reference(
                "node",
                NodeKind::ExternalClaim,
                "identity",
                ProviderOrData::Provider {
                    provider_id: provider.into(),
                    snapshot_id: snapshot.into(),
                    request_fingerprint: request.into(),
                },
            )
        };
        let left = node("provider|snapshot", "id", "request");
        let right = node("provider", "snapshot|id", "request");
        let moved = node("provider|snapshot", "id|request", "other");
        assert_eq!(node_digest(&left, DIGEST_LEGACY), node_digest(&right, DIGEST_LEGACY));
        assert_ne!(node_digest(&left, DIGEST_CURRENT), node_digest(&right, DIGEST_CURRENT));
        assert_ne!(node_digest(&left, DIGEST_CURRENT), node_digest(&moved, DIGEST_CURRENT));
    }

    #[test]
    fn sealing_refuses_a_second_identity_that_the_wire_cannot_preserve() {
        let mut node = reference("a", "c");
        node.identity = "different".into();
        assert!(matches!(
            CompositionBundle::new(vec![node], &[], &BundleLimits::default()),
            Err(BundleError::Refused { stage: BundleStage::EdgeDigestMismatch, .. })
        ));
    }

    #[test]
    fn replay_exposes_the_same_inspected_pairs_as_loading_the_seal() {
        let limits = BundleLimits::default();
        let node = reference("a", "c").with_inspected("mean", 1.0).with_inspected("cost", 2.0);
        let mut bundle = CompositionBundle::new(vec![node.clone()], &[], &limits).unwrap();
        // Equivalent current wire spelling, including a repeated pair.
        bundle.nodes[0].inspected = node.with_inspected("mean", 1.0).inspected;
        let old = CompositionBundle::seal(bundle.nodes.clone(), &BTreeSet::new(), DIGEST_UNSORTED)
            .unwrap();
        for seal in [bundle, old] {
            let bytes = seal.to_bytes("receipt", &limits).unwrap();
            let loaded = CompositionBundle::from_bytes(&bytes, seal.identity(), &limits).unwrap();
            let consumed = BundleConsumer::new()
                .consume(&bytes, &limits, seal.identity(), &SuppliedSources::default())
                .unwrap();
            assert_eq!(consumed.nodes()[0].inspected, loaded.nodes()[0].inspected);
        }
    }

    /// The v1 `|` join let `("a|b", "c")` and `("a", "b|c")` share a node digest; the framed
    /// form keeps them apart, a plain reference keeps its v1 digest, and the v1 digest is
    /// still reproducible for verification.
    #[test]
    fn requires_fields_are_framed_when_they_contain_the_separator() {
        let left = reference("a|b", "c");
        let right = reference("a", "b|c");
        assert_eq!(node_digest(&left, DIGEST_LEGACY), node_digest(&right, DIGEST_LEGACY));
        assert_ne!(node_digest(&left, DIGEST_CURRENT), node_digest(&right, DIGEST_CURRENT));
        let plain = reference("a", "c");
        assert_eq!(node_digest(&plain, DIGEST_CURRENT), node_digest(&plain, DIGEST_LEGACY));
        assert_ne!(
            node_digest(&plain, DIGEST_CURRENT),
            node_digest(&reference("a", "d"), DIGEST_CURRENT)
        );
        let pairs = [("mean", 1.0), ("cost", 2.0), ("bound", 3.0)];
        crate::identity_laws::set_laws(&pairs, |items| {
            let mut node = reference("a", "c");
            node.inspected = items.iter().map(|(key, value)| ((*key).to_owned(), *value)).collect();
            Some(node_digest(&node, DIGEST_CURRENT))
        });
        let mut reassociated = reference("a", "c");
        reassociated.inspected =
            vec![("mean".to_owned(), 2.0), ("cost".to_owned(), 1.0), ("bound".to_owned(), 3.0)];
        let mut associated = reference("a", "c");
        associated.inspected =
            vec![("mean".to_owned(), 1.0), ("cost".to_owned(), 2.0), ("bound".to_owned(), 3.0)];
        assert_ne!(
            node_digest(&associated, DIGEST_CURRENT),
            node_digest(&reassociated, DIGEST_CURRENT),
            "sorting keys apart from their values would hide the swap"
        );
        crate::identity_laws::set_laws(&pairs, |items| {
            let mut node = reference("a", "c");
            node.inspected = items.iter().map(|(key, value)| ((*key).to_owned(), *value)).collect();
            CompositionBundle::new(vec![node], &[], &BundleLimits::default())
                .ok()
                .map(|bundle| bundle.identity().to_owned())
        });
    }
}

#[cfg(test)]
mod identity_collection_review {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn site_bundle_node_digest_and_edge_associations() {
        let mut ids = BTreeSet::new();
        for nodes_order in 0..2 {
            for nodes_digest in 0..2 {
                for chain in 0..2 {
                    for edges in 0..2 {
                        let mut nodes = vec![
                            BundleNode::embedded("a", NodeKind::Distribution, "id-a", vec![]),
                            BundleNode::embedded("b", NodeKind::Distribution, "id-b", vec![]),
                        ];
                        if nodes_order == 1 {
                            nodes.reverse();
                        }
                        let mut node_digests = vec!["n1".into(), "n2".into()];
                        if nodes_digest == 1 {
                            node_digests.reverse();
                        }
                        let mut digests = vec!["c1".into(), "c2".into()];
                        if chain == 1 {
                            digests.reverse();
                        }
                        let edge = if edges == 0 {
                            BundleEdge {
                                from: "a".into(),
                                to: "b".into(),
                                upstream_digest: "d".into(),
                            }
                        } else {
                            BundleEdge {
                                from: "b".into(),
                                to: "a".into(),
                                upstream_digest: "d".into(),
                            }
                        };
                        let derived = Derived {
                            order: vec![0, 1],
                            parents: vec![vec![], vec![]],
                            node_digests,
                            digests,
                            edges: vec![edge],
                        };
                        assert_eq!(nodes.len(), derived.node_digests.len());
                        assert_eq!(nodes.len(), derived.digests.len());
                        assert!(ids.insert(bundle_identity(&nodes, &derived)));
                    }
                }
            }
        }
    }
}
