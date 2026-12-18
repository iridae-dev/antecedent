//! The node record shared by the saved-study container and the composition bundle.
//!
//! A node has an id, a kind, a declared identity, a source, and input edges that carry the
//! upstream node's digest. The source is either the artifact held verbatim
//! ([`NodeSource::Embedded`]) or a reference that a supplied provider or data source must
//! resolve ([`NodeSource::Reference`]). The kind vocabulary belongs to the container that
//! uses the record, so the record is generic over it: the bundle uses its own node kinds and
//! the study container uses the operation or family name as text.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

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
    #[doc(hidden)]
    #[must_use]
    pub fn is_v1_plain(&self) -> bool {
        self.fields().iter().all(|field| !field.contains('|'))
    }

    /// The v2 form: the kind and every field framed, so a `|` inside a field cannot move
    /// content to the next field.
    #[doc(hidden)]
    pub fn write_v2(&self, writer: &mut antecedent_core::CanonicalWriter) {
        let kind = match self {
            Self::Provider { .. } => "provider",
            Self::Data { .. } => "data",
        };
        writer.text("requires.v2").text(kind).texts(&self.fields());
    }

    /// The v1 form: the kind and the fields joined by `|`.
    #[doc(hidden)]
    #[must_use]
    pub fn canonical(&self) -> String {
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

/// One node of a composed result or a saved study.
#[derive(Clone, Debug, PartialEq)]
pub struct NodeRecord<K> {
    /// Identity within the container.
    pub id: String,
    /// What the node stands for.
    pub kind: K,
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

impl<K> NodeRecord<K> {
    /// An embedded node.
    #[must_use]
    pub fn embedded(id: &str, kind: K, identity: &str, bytes: Vec<u8>) -> Self {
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
    pub fn reference(id: &str, kind: K, identity: &str, requires: ProviderOrData) -> Self {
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

/// A dependency carrying the upstream node's digest.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NodeEdge {
    /// Upstream node.
    pub from: String,
    /// Dependent node.
    pub to: String,
    /// Digest of the upstream node (lowercase hex).
    pub upstream_digest: String,
}

fn frame(buffer: &mut Vec<u8>, field: &[u8]) {
    buffer.extend_from_slice(&(field.len() as u64).to_le_bytes());
    buffer.extend_from_slice(field);
}

/// The digest a node presents to its dependents.
///
/// It covers the node's kind, declared identity, what holds its content (the embedded
/// bytes, or the reference and what must be supplied for it) and the digests of its inputs
/// in the order given, so a changed upstream node changes every dependent. Lowercase hex.
#[must_use]
pub fn node_digest<K: AsRef<str>>(record: &NodeRecord<K>, upstream: &[&str]) -> String {
    let mut buffer = Vec::new();
    frame(&mut buffer, b"antecedent study node v1");
    frame(&mut buffer, record.id.as_bytes());
    frame(&mut buffer, record.kind.as_ref().as_bytes());
    frame(&mut buffer, record.identity.as_bytes());
    match &record.source {
        NodeSource::Embedded { bytes } => {
            frame(&mut buffer, b"embedded");
            frame(&mut buffer, antecedent_core::blake3_hex(bytes).as_bytes());
        }
        NodeSource::Reference { identity, requires } => {
            frame(&mut buffer, b"reference");
            frame(&mut buffer, identity.as_bytes());
            frame(&mut buffer, requires.canonical().as_bytes());
        }
    }
    for digest in upstream {
        frame(&mut buffer, digest.as_bytes());
    }
    antecedent_core::blake3_hex(&buffer)
}
