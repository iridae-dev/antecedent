//! Format 0.7 saved study (`study`).
//!
//! The container is the existing CAUSAL frame: magic `CAUSAL\0\0`, a canonical
//! CBOR manifest, length-prefixed sections, BLAKE3 over the on-wire bytes, and
//! zstd for a logical section at or above 4 KiB. Format version is 0.7. The
//! sections are:
//!
//! * `program.invariant` — the writer output, stored byte for byte: program identity,
//!   data-snapshot identity, plan-schema version and continuation recipe;
//! * `program.catalog` — one row per role (and per source id): digest, length, and inline or
//!   external placement;
//! * `program.claim` — the sealed analysis result, when the study carries one;
//! * `program.body.<role>` — inline bytes for that role;
//! * `study.source.<id>` — an imported source, placed through the same catalog;
//! * `study.plan` — the canonical plan payload, opaque to this layer;
//! * `study.seals` — per node law identity and content digest;
//! * `study.statements` — per node statements with standing, outside the identity;
//! * `study.graph` and `study.embedded.<id>` — nodes in the record the composition bundle
//!   uses ([`crate::study_node`]): an embedded node holds an earlier per-family artifact
//!   verbatim and is verified by that family's consumer when opened, a reference node
//!   names what must be supplied, and an edge carries the upstream node's digest;
//! * `study.node.<id>` — optional stored node values, so a load returns the recorded outcome.
//!
//! An external row keeps the caller’s URI and has no body section. Opening
//! accepts bytes the caller’s resolver supplies for that URI. The expected
//! program identity is the retained digest of the invariant and is never read
//! out of the container, so statements, node values and the plan do not enter it; the
//! digest of the container bytes covers them. [`open_expecting`] binds that digest before
//! reading the catalog or sealed claim. Each resolved body must have the catalog’s length and
//! BLAKE3 digest. Source rows must also rebuild to the content digest the
//! catalog declares. `compiled_study_v1` is refused with a reason that names the conversion.
//!
//! This layer validates and opens the container. Estimator replay belongs to the
//! executable study reader, and replay of a plan belongs to the plan's own reader. A
//! required body the resolver does not supply leaves the bound sealed claim available. A
//! mismatched expectation, a node whose consumer recomputes another identity, or a body that
//! fails its digest is refused.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::{BTreeMap, BTreeSet};

use antecedent_core::route_memory::RouteMemoryProfile;
use antecedent_data::OwnedColumnarStorage;
use serde::{Deserialize, Serialize};

use crate::catalog_role::{self, RETAINED_SUMMARY, SOURCE_ROWS};
use crate::container::{
    ArtifactManifest, CompressPolicy, EncodedArtifact, SectionBytes, pack_section_shared,
};
use crate::convert::{from_cbor, to_cbor};
use crate::error::IoError;
use crate::retained_artifact::{
    RetainedArtifactIdentity, artifact_identity, bind_retained_artifact,
};
use crate::source_witness::{SourceWitnessLimits, SourceWitnessWire};
use crate::study_node::{NodeEdge, NodeRecord, NodeSource, ProviderOrData, node_digest};
use crate::wire::{ArtifactKind, FormatVersion, ProvenanceWire, SemanticVersion};

/// Artifact kind of a saved study.
pub const KIND: &str = crate::artifact_kinds::STUDY;
/// Format of [`KIND`]. It is not migrated to 0.5.
pub const FORMAT: FormatVersion = FormatVersion { major: 0, minor: 7 };
/// Artifact kind of the earlier saved study, which a reader refuses.
pub const RETIRED_KIND: &str = crate::artifact_kinds::RETIRED_COMPILED_STUDY;
/// Canonical plan payload, held opaque.
pub const PLAN_SECTION: &str = "study.plan";
/// Per node law identities and content digests.
pub const SEALS_SECTION: &str = "study.seals";
/// Per node statements with standing, outside the identity.
pub const STATEMENTS_SECTION: &str = "study.statements";
/// Node records and edges.
pub const GRAPH_SECTION: &str = "study.graph";
/// Catalog schema version.
pub const CATALOG_VERSION: u16 = 1;
/// Exact writer output.
pub const INVARIANT_SECTION: &str = "program.invariant";
/// Role, digest, length, and placement.
pub const CATALOG_SECTION: &str = "program.catalog";
/// Sealed analysis-result claim, when the study carries one.
pub const CLAIM_SECTION: &str = "program.claim";

const ARTIFACT_ID: &str = "compiled-study";
const INVARIANT_MAGIC: &[u8] = b"ANTSTUDY1\0";

/// The separately retained invariant of a compiled study with a claim or continuation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StudyInvariant {
    /// Program identity advertised by the analysis-result contract.
    pub program: [u8; 32],
    /// Data-snapshot identity advertised by the analysis-result contract.
    pub data_snapshot: [u8; 32],
    /// Versioned continuation recipe from the executable study writer.
    pub continuation: Vec<u8>,
    /// Schema version of the plan payload in `study.plan`; zero when the study holds no plan.
    #[serde(default)]
    pub plan_schema: u16,
}

impl StudyInvariant {
    /// Encode the invariant as the exact bytes to retain and pass to [`write`].
    ///
    /// # Errors
    /// CBOR encoding failure.
    pub fn encode(&self) -> Result<Vec<u8>, IoError> {
        let mut bytes = INVARIANT_MAGIC.to_vec();
        bytes.extend(to_cbor(self)?);
        Ok(bytes)
    }

    /// Decode a typed invariant, returning `None` for opaque catalog-only invariants.
    ///
    /// # Errors
    /// Malformed CBOR after the typed invariant prefix.
    pub fn decode(bytes: &[u8]) -> Result<Option<Self>, IoError> {
        bytes.strip_prefix(INVARIANT_MAGIC).map(from_cbor).transpose()
    }

    /// Decode an invariant under its separately retained identity.
    ///
    /// # Errors
    /// As [`Self::decode`], or a retained identity mismatch.
    pub fn decode_expecting(
        bytes: &[u8],
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
    ) -> Result<Option<Self>, IoError> {
        crate::retained_artifact::load_expecting(bytes, retained, Self::decode)
    }
}

/// Section id of an embedded node's artifact.
#[must_use]
pub fn embedded_section(id: &str) -> String {
    format!("study.embedded.{id}")
}

/// Section id of a node's stored values.
#[must_use]
pub fn node_section(id: &str) -> String {
    format!("study.node.{id}")
}

/// Section id of an imported source.
#[must_use]
pub fn source_section(id: &str) -> String {
    format!("study.source.{id}")
}

/// Section id of an inline body.
#[must_use]
pub fn body_section(role: &str) -> String {
    format!("program.body.{role}")
}

/// Where a role’s bytes live.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Placement {
    /// Bytes are a `program.body.<role>` section.
    Inline,
    /// The caller’s URI. Opening takes the bytes from the resolver.
    External {
        /// Opaque URI, stored as the caller wrote it.
        uri: String,
    },
}

/// One continuation or producer payload.
#[derive(Clone, Debug)]
pub struct StudyBody {
    /// Catalog role. See [`crate::catalog_role`].
    pub role: String,
    /// Payload bytes. For [`catalog_role::SOURCE_ROWS`], a [`SourceWitnessWire`].
    pub bytes: Vec<u8>,
    /// `None` stores the bytes inline.
    pub external_uri: Option<String>,
    /// An unresolved required body blocks resume.
    pub required: bool,
    /// Summary-only retention. Refit stays refused.
    pub summary_only: bool,
    /// Variable names for [`catalog_role::SOURCE_ROWS`], in column order.
    pub names: Vec<String>,
}

/// What [`write`] stores.
#[derive(Clone, Copy)]
pub struct StudyParts<'a> {
    /// Exact writer output. Opening returns these bytes unchanged.
    pub invariant: &'a [u8],
    /// Catalog roles.
    pub bodies: &'a [StudyBody],
    /// Analysis-result container, loaded as the sealed claim.
    pub claim: Option<&'a [u8]>,
}

/// One node of the saved plan: the record the composition bundle uses, with the family or
/// operation name as its kind.
pub type StudyNode = NodeRecord<String>;

/// A node's law identity and content digest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SealWire {
    /// Node the seal belongs to.
    pub node: String,
    /// Identity of the law the node declares.
    pub law_identity: String,
    /// Digest of the node's content.
    pub content_digest: String,
    /// The seal is a terminal report's, not an intermediate node's.
    pub terminal: bool,
}

/// A statement about a node, with the standing it had when written. Standing is outside the
/// identity and is evaluated again when the study is used.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StatementWire {
    /// Node the statement is about.
    pub node: String,
    /// Standing at the time of writing.
    pub standing: String,
    /// The statement.
    pub text: String,
}

/// Stored values of a node, kept so a load returns the recorded outcome without recomputation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoredNode {
    /// Node the values belong to.
    pub id: String,
    /// Encoded values.
    pub bytes: Vec<u8>,
}

/// An imported source, placed through the catalog like any other body.
#[derive(Clone, Debug)]
pub struct StudySource {
    /// Source id, unique within the study.
    pub id: String,
    /// The body and its placement.
    pub body: StudyBody,
}

/// What a saved study stores beyond the invariant, catalog bodies and claim.
#[derive(Clone, Copy, Default)]
pub struct StudyExtras<'a> {
    /// Canonical plan payload.
    pub plan: Option<&'a [u8]>,
    /// Node seals.
    pub seals: &'a [SealWire],
    /// Node statements.
    pub statements: &'a [StatementWire],
    /// Nodes; an embedded node's bytes are stored verbatim.
    pub nodes: &'a [StudyNode],
    /// Edges, each carrying the upstream node's digest ([`node_digests`]).
    pub edges: &'a [NodeEdge],
    /// Stored node values.
    pub values: &'a [StoredNode],
    /// Imported sources.
    pub sources: &'a [StudySource],
    /// The scheme of the edge digests when the caller defines them. `None` means the digests
    /// are [`node_digests`], which both the writer and the reader check. A named scheme (the
    /// composition bundle's own Merkle digests) is carried as written and checked by the
    /// reader of that scheme; only the graph's shape is checked here.
    pub digest_scheme: Option<&'a str>,
}

/// Recompute the identity an embedded artifact of `kind` carries, or `None` when no consumer
/// is registered for the kind. The arguments are the kind, the identity the node declares and
/// the artifact bytes. The consumer is the family's own reader: it verifies the bytes as it
/// recomputes, and a reader that takes an expected identity binds the declared one.
pub type NodeConsumer<'a> = dyn Fn(&str, &str, &[u8]) -> Option<Result<String, IoError>> + 'a;

fn no_consumer(_: &str, _: &str, _: &[u8]) -> Option<Result<String, IoError>> {
    None
}

/// Bytes of a compiled study and the program identity the caller retains apart from them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WrittenStudy {
    /// CAUSAL container.
    pub bytes: Vec<u8>,
    /// Digest of the invariant. Pass it to [`open`]; it is not taken from the container.
    pub expected_identity: String,
}

/// A required role the resolver did not supply.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnresolvedBody {
    /// Catalog role.
    pub role: String,
    /// External URI, when the row is not inline.
    pub uri: Option<String>,
}

/// A compiled study after acceptance.
#[derive(Clone, Debug)]
pub struct OpenedStudy {
    /// The executable study reader successfully reproduced the saved estimator.
    pub resumable: bool,
    /// Required roles with no bytes.
    pub unresolved: Vec<UnresolvedBody>,
    /// Layer 5 quote of the source shape, when every required body matched.
    pub layer5_bytes: Option<u64>,
    /// Point estimate from the executable study reader, when it replayed the estimator.
    pub estimate: Option<f64>,
    /// Sealed claim, when `program.claim` is present.
    pub claim: Option<crate::AnalysisResultLoad>,
    /// `Some` when a retained summary refuses refit.
    pub refit_refused: Option<String>,
    /// A callback role is in the catalog, so a live call needs the caller object.
    pub callback_requires_caller: bool,
    /// The caller supplied that object.
    pub callback_live: bool,
    /// `program.invariant`, unchanged.
    pub invariant: Vec<u8>,
    /// Variable names in the verified source catalog entry, in source column order.
    pub source_names: Option<Vec<String>>,
    /// Resolved role bytes.
    pub bodies: BTreeMap<String, Vec<u8>>,
    /// Canonical plan payload, when the study holds one.
    pub plan: Option<Vec<u8>>,
    /// Node seals.
    pub seals: Vec<SealWire>,
    /// Node statements, as written; standing is evaluated again by the user of the study.
    pub statements: Vec<StatementWire>,
    /// Nodes, with embedded bytes filled in and verified by their family's consumer.
    pub nodes: Vec<StudyNode>,
    /// Edges, each checked against the digest of its upstream node.
    pub edges: Vec<NodeEdge>,
    /// Stored node values.
    pub node_values: BTreeMap<String, Vec<u8>>,
    /// Resolved imported sources, by source id.
    pub sources: BTreeMap<String, Vec<u8>>,
    /// The caller-defined edge digest scheme, when the edges are not [`node_digests`].
    pub digest_scheme: Option<String>,
}

impl OpenedStudy {
    /// Replay the plan the study holds.
    ///
    /// # Errors
    /// Always: the plan is held as an opaque payload and has no recomputation path yet. The
    /// recorded outcome is what a load returns.
    pub fn replay_plan(&self) -> Result<(), IoError> {
        Err(IoError::Refused {
            code: antecedent_core::reason_code!("route_not_supported"),
            message: format!(
                "{} the saved plan is an opaque payload; load the recorded outcome",
                antecedent_core::reason_details::compiled_study::PLAN_REPLAY_UNAVAILABLE
            ),
        })
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "placement", rename_all = "snake_case", deny_unknown_fields)]
enum PlacementWire {
    Inline,
    External { uri: String },
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct EntryWire {
    role: String,
    digest: String,
    length: u64,
    placement: PlacementWire,
    required: bool,
    summary_only: bool,
    content_digest: Option<String>,
    rows: Option<u64>,
    columns: Option<u64>,
    names: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    source_id: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct ReferenceWire {
    identity: String,
    requires: ProviderOrData,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct NodeWire {
    id: String,
    kind: String,
    identity: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reference: Option<ReferenceWire>,
    facts: BTreeMap<String, String>,
    inspected: Vec<(String, f64)>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct EdgeWire {
    from: String,
    to: String,
    upstream_digest: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct GraphWire {
    nodes: Vec<NodeWire>,
    edges: Vec<EdgeWire>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    digest_scheme: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct CatalogWire {
    version: u16,
    entries: Vec<EntryWire>,
    estimate_bits: Option<u64>,
}

fn refused(message: impl Into<String>) -> IoError {
    IoError::Refused {
        code: antecedent_core::reason_code!("invalid_argument"),
        message: message.into(),
    }
}

/// Layer 5 byte quote of a source with `rows` and `columns`.
///
/// # Errors
///
/// The shape is empty or the quote does not fit in `u64`.
pub fn layer5_quote(rows: u64, columns: u64) -> Result<u64, IoError> {
    if rows == 0 || columns == 0 {
        return Err(refused("layer 5 quote needs a source shape"));
    }
    RouteMemoryProfile::design(rows, columns)
        .estimate()
        .map(antecedent_core::RouteMemoryEstimate::total)
        .map_err(|error| refused(format!("layer 5 quote: {error}")))
}

/// Content digest of source-row bytes, which must be a [`SourceWitnessWire`].
///
/// # Errors
///
/// The bytes are not a witness, or they do not rebuild under `names`.
pub fn source_content_digest(bytes: &[u8], names: &[String]) -> Result<[u8; 32], IoError> {
    let witness = from_cbor(bytes)?;
    witness_content_digest(&witness, names)
}

fn witness_content_digest(
    witness: &SourceWitnessWire,
    names: &[String],
) -> Result<[u8; 32], IoError> {
    let storage = witness.to_storage(names, &SourceWitnessLimits::default())?;
    Ok(storage.content_digest())
}

/// Accept source bytes only when they rebuild to `declared`.
///
/// # Errors
///
/// The witness does not rebuild, or its content digest is not `declared`.
pub fn accept_source_body(
    bytes: &[u8],
    names: &[String],
    declared: &[u8; 32],
) -> Result<[u8; 32], IoError> {
    check_content_digest(source_content_digest(bytes, names)?, declared)
}

fn check_content_digest(got: [u8; 32], declared: &[u8; 32]) -> Result<[u8; 32], IoError> {
    if got != *declared {
        return Err(refused("source content digest does not match the catalog"));
    }
    Ok(got)
}

fn source_shape(witness: &SourceWitnessWire) -> Result<(u64, u64), IoError> {
    let columns = u64::try_from(witness.columns.len()).map_err(|_| IoError::TooLarge)?;
    if columns == 0 || witness.row_count == 0 {
        return Err(refused("source rows need a nonempty table"));
    }
    Ok((witness.row_count, columns))
}

/// The digest scheme a study's graph names, read without trusting the container: for routing a
/// container to its consumer before the retained identity is applied.
///
/// # Errors
/// A container that is not readable or is not a study.
pub fn graph_digest_scheme(bytes: &[u8]) -> Result<Option<String>, IoError> {
    let artifact = EncodedArtifact::read_from(bytes)?;
    if artifact.manifest.artifact_kind != ArtifactKind::Other(KIND.into()) {
        return Err(refused("not a study container"));
    }
    section_data(&artifact, GRAPH_SECTION)
        .map(from_cbor::<GraphWire>)
        .transpose()
        .map(|graph| graph.and_then(|graph| graph.digest_scheme))
}

/// The identity of the invariant the container itself holds. This is the integrity-only
/// reading a loader without a retained identity falls back to (deprecated for every artifact
/// family): it proves the container is internally consistent, never that it is the study the
/// caller retained.
///
/// # Errors
/// A container that is not readable or is not a study.
#[doc(hidden)]
pub fn unbound_invariant_identity(bytes: &[u8]) -> Result<RetainedArtifactIdentity, IoError> {
    let artifact = EncodedArtifact::read_from(bytes)?;
    validate_container(&artifact)?;
    Ok(RetainedArtifactIdentity::of_bytes(invariant_section(&artifact)?))
}

/// Node id of the artifact a per-family export holds.
pub const FAMILY_NODE_ID: &str = "artifact";
const FAMILY_CONTINUATION: &[u8] = b"family-export";

/// The invariant of a study that is one per-family artifact: the program identity is the
/// digest of the family kind and the identity the family declares, so retaining the
/// container's expectation retains that identity.
///
/// # Errors
/// CBOR encoding failure.
pub fn family_invariant(kind: &str, identity: &str) -> Result<Vec<u8>, IoError> {
    StudyInvariant {
        program: family_program(kind, identity),
        data_snapshot: [0; 32],
        continuation: FAMILY_CONTINUATION.to_vec(),
        plan_schema: 0,
    }
    .encode()
}

/// Wrap one per-family artifact of a known kind as a study container with a single embedded
/// node. `identity` is the identity the family declares for the artifact. The returned
/// `expected_identity` is the expectation of the container's retained invariant: keep it
/// apart from the bytes and pass it to the reader.
///
/// This is the one call a per-family `export` makes. A family that exported its own file kind
/// before returns `wrap_family_artifact(KIND, &identity, &bytes)` instead of the bytes: the
/// family keeps its encoder and its consumer unchanged, the consumer becomes the node consumer
/// registered for `KIND` (see [`NodeConsumer`]), and the container's expectation replaces the
/// family-specific expectation the caller retained. When the family's operation later runs on
/// the shared plan, its node stops being embedded and this call goes away with its export.
///
/// # Errors
/// An empty artifact, or a container encoding failure.
pub fn wrap_family_artifact(
    kind: &str,
    identity: &str,
    artifact: &[u8],
) -> Result<WrittenStudy, IoError> {
    let invariant = family_invariant(kind, identity)?;
    let nodes = [StudyNode::embedded(FAMILY_NODE_ID, kind.to_owned(), identity, artifact.to_vec())];
    write_study(
        StudyParts { invariant: &invariant, bodies: &[], claim: None },
        StudyExtras { nodes: &nodes, ..StudyExtras::default() },
    )
}

/// The embedded node of a study written by [`wrap_family_artifact`], when it is one.
#[must_use]
pub fn family_node(opened: &OpenedStudy) -> Option<&StudyNode> {
    (opened.nodes.len() == 1 && opened.plan.is_none() && opened.digest_scheme.is_none())
        .then(|| &opened.nodes[0])
        .filter(|node| node.id == FAMILY_NODE_ID)
}

/// The study container a per-family `export` returns for the encoding `artifact` of family
/// `kind`: [`wrap_family_artifact`], returning the container bytes.
///
/// `identity` holds the family's own sealed identities (its seal, or its premises and data
/// digests): one part is declared as a JSON string, several as a JSON array of strings, the form
/// the Python wrapper reads back. A family that has no identity of its own passes an empty list
/// and is identified by the content digest of its encoding. The container-byte digest and the
/// expected identity stay distinct checks.
///
/// # Errors
/// As [`wrap_family_artifact`].
#[doc(hidden)]
pub fn export_family_artifact(
    kind: &str,
    identity: &[&str],
    artifact: impl AsRef<[u8]>,
) -> Result<Vec<u8>, IoError> {
    let artifact = artifact.as_ref();
    let declared = match identity {
        [] => serde_json::to_string(&antecedent_core::blake3_hex(artifact)),
        [one] => serde_json::to_string(one),
        many => serde_json::to_string(many),
    }
    .map_err(|error| IoError::Convert(error.to_string()))?;
    wrap_family_artifact(kind, &declared, artifact).map(|written| written.bytes)
}

/// A study container and the identity a consumer retains for it, for tests of the `*_expecting`
/// loaders: the container holds a node of a kind no family reads, so a loader refuses it with its
/// own refusal once the retained identity binds.
#[doc(hidden)]
pub fn retained_fixture() -> (Vec<u8>, RetainedArtifactIdentity) {
    let written = wrap_family_artifact("retained_fixture", "\"fixture\"", b"not an artifact")
        .expect("the fixture container encodes");
    let retained = RetainedArtifactIdentity::from_hex(&written.expected_identity)
        .expect("the written identity is hex");
    (written.bytes, retained)
}

/// The kind of the family artifact a single-node study container holds, for recognising what
/// bytes are. `None` for anything else: bare family bytes and a manifest that is no study
/// container are never recognised.
#[must_use]
pub fn family_artifact_kind(bytes: &[u8]) -> Option<String> {
    open_family(bytes, None, None).ok().map(|family| family.kind)
}

/// The family artifact a study container holds as its one embedded node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FamilyArtifact {
    /// The family kind the node declares, as passed to [`wrap_family_artifact`].
    pub kind: String,
    /// The identity the family declares for the artifact.
    pub identity: String,
    /// The family's own artifact bytes, as its reader takes them.
    pub bytes: Vec<u8>,
}

fn retired_family_refusal(detail: &str) -> IoError {
    IoError::Refused {
        code: antecedent_core::reason_code!("invalid_argument"),
        message: format!(
            "{} {detail}; a saved family artifact is a `{KIND}` container written by export, so \
             export it again with the current release",
            antecedent_core::reason_details::compiled_study::RETIRED_FORMAT
        ),
    }
}

/// Open the single-node study container a per-family `export` returns and hand back the family
/// artifact it embeds. This is the first step of every reader of exported bytes: the family's
/// own reader then takes [`FamilyArtifact::bytes`] as before.
///
/// The container is read under the ambient artifact byte ceiling
/// ([`crate::artifact_admission::artifact_byte_ceiling_ambient`]). The node's kind must equal
/// `kind`, and its kind and identity must be the ones the container's invariant covers, so
/// the node cannot be edited apart from the retained expectation. The family reader still
/// binds the identity it recomputes.
///
/// # Errors
/// Bare family bytes, a container of another top-level kind, a container that is not a single
/// family node, or a node of another family is refused with `compiled_study.retired_format`;
/// an edited kind or identity, an unreadable container, or a size beyond the ceiling is
/// refused as the container reader refuses it.
pub fn open_family_artifact(bytes: &[u8], kind: &str) -> Result<FamilyArtifact, IoError> {
    open_family(bytes, Some(kind), None)
}

/// [`open_family_artifact`], admitting only the container whose invariant is the one the
/// consumer retained ([`WrittenStudy::expected_identity`], or the identity of
/// [`family_invariant`]): the invariant binds to `retained` before the node is read.
///
/// # Errors
/// As [`open_family_artifact`], and `external_binding_mismatch` when the container is not the
/// retained one.
pub fn open_family_artifact_expecting(
    bytes: &[u8],
    kind: &str,
    retained: &RetainedArtifactIdentity,
) -> Result<FamilyArtifact, IoError> {
    open_family(bytes, Some(kind), Some(retained))
}

/// Admit `bytes` only as the container the consumer retained: the container's invariant binds
/// to `retained`. Bytes that are no study container are refused as the retired format; the
/// conversion of an earlier file is never a fallback inside a reader.
///
/// # Errors
/// `compiled_study.retired_format` for bytes that are no study container, the container
/// reader's refusal for a damaged container, and `external_binding_mismatch` when the
/// container is not the retained one.
pub fn bind_family_container(
    bytes: &[u8],
    retained: &RetainedArtifactIdentity,
) -> Result<(), IoError> {
    let limits = crate::container::ContainerLimits::for_byte_ceiling(
        crate::artifact_admission::artifact_byte_ceiling_ambient(),
    );
    let artifact = match EncodedArtifact::read_from_with_limits(bytes, &limits) {
        Ok(artifact) => artifact,
        Err(error @ IoError::TooLarge) => return Err(error),
        // A damaged container is refused as the container reader refuses it, never mistaken
        // for an earlier format.
        Err(error) if bytes.starts_with(crate::container::MAGIC) => return Err(error),
        Err(_) => return Err(retired_family_refusal("these bytes are not a study container")),
    };
    if artifact.manifest.artifact_kind != ArtifactKind::Other(KIND.into()) {
        return Err(retired_family_refusal("these bytes are not a study container"));
    }
    bind_retained_artifact(invariant_section(&artifact)?, retained)
}

/// Run `load` on the container `bytes` only after it binds to the retained identity
/// ([`bind_family_container`]); the `*_expecting` loaders of exported family bytes share this
/// body, as the loaders of bare bytes shared `load_expecting`. `load` takes the container bytes
/// and opens them itself, refusing bytes that are no container as the retired format.
///
/// # Errors
/// `external_binding_mismatch` (converted into the loader's error) when the bytes are not the
/// retained artifact; otherwise whatever `load` returns.
pub fn load_family_expecting<T, E: From<IoError>>(
    bytes: &[u8],
    retained: &RetainedArtifactIdentity,
    load: impl FnOnce(&[u8]) -> Result<T, E>,
) -> Result<T, E> {
    bind_family_container(bytes, retained).map_err(E::from)?;
    load(bytes)
}

fn open_family(
    bytes: &[u8],
    kind: Option<&str>,
    retained: Option<&RetainedArtifactIdentity>,
) -> Result<FamilyArtifact, IoError> {
    let limits = crate::container::ContainerLimits::for_byte_ceiling(
        crate::artifact_admission::artifact_byte_ceiling_ambient(),
    );
    let artifact = match EncodedArtifact::read_from_with_limits(bytes, &limits) {
        Ok(artifact) => artifact,
        Err(error @ IoError::TooLarge) => return Err(error),
        // A damaged container is refused as the container reader refuses it, never mistaken
        // for an earlier format.
        Err(error) if bytes.starts_with(crate::container::MAGIC) => return Err(error),
        Err(_) => return Err(retired_family_refusal("these bytes are not a study container")),
    };
    if artifact.manifest.artifact_kind != ArtifactKind::Other(KIND.into()) {
        return Err(retired_family_refusal("these bytes are not a study container"));
    }
    validate_container(&artifact)?;
    let invariant = invariant_section(&artifact)?;
    if let Some(retained) = retained {
        bind_retained_artifact(invariant, retained).map_err(invariant_identity_refusal)?;
    }
    let echo = |_: &str, identity: &str, _: &[u8]| Some(Ok(identity.to_owned()));
    let (opened, _) = open_bound_study(&artifact, invariant, &|_| None, false, &echo)?;
    let node = family_node(&opened)
        .ok_or_else(|| retired_family_refusal("this study is not one family artifact"))?;
    if kind.is_some_and(|kind| node.kind != kind) {
        return Err(retired_family_refusal(&format!(
            "this study holds a `{}` artifact, not a `{}` one",
            node.kind,
            kind.unwrap_or_default()
        )));
    }
    let NodeSource::Embedded { bytes } = &node.source else {
        return Err(retired_family_refusal("the family node holds no artifact"));
    };
    Ok(FamilyArtifact {
        kind: node.kind.clone(),
        identity: node.identity.clone(),
        bytes: bytes.clone(),
    })
}

fn section(id: &str, bytes: &[u8]) -> (crate::wire::SectionDescriptor, SectionBytes) {
    pack_section_shared(id, "application/octet-stream", bytes.into(), CompressPolicy::Auto)
}

fn admit_catalog_role<'a>(roles: &mut BTreeSet<&'a str>, role: &'a str) -> Result<(), IoError> {
    if !catalog_role::is_role(role) {
        return Err(refused(format!("unknown catalog role `{role}`")));
    }
    if !roles.insert(role) {
        return Err(refused(format!("catalog role `{role}` is repeated")));
    }
    Ok(())
}

fn valid_id(id: &str) -> bool {
    !id.is_empty() && !id.chars().any(char::is_control)
}

fn admit_id(ids: &mut BTreeSet<String>, what: &str, id: &str) -> Result<(), IoError> {
    if !valid_id(id) {
        return Err(refused(format!("{what} id `{id}` is empty or holds a control character")));
    }
    if !ids.insert(id.to_owned()) {
        return Err(refused(format!("{what} id `{id}` is repeated")));
    }
    Ok(())
}

/// The digest each node presents to its dependents, from its record and its input edges.
///
/// A caller building [`StudyExtras::edges`] reads each edge's `upstream_digest` here.
///
/// # Errors
/// A repeated or unknown node id, an edge to itself, or a cycle.
pub fn node_digests(
    nodes: &[StudyNode],
    edges: &[NodeEdge],
) -> Result<BTreeMap<String, String>, IoError> {
    let mut by_id = BTreeMap::new();
    for node in nodes {
        if by_id.insert(node.id.as_str(), node).is_some() {
            return Err(refused(format!("node id `{}` is repeated", node.id)));
        }
    }
    let mut incoming: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    let mut pending: BTreeMap<&str, usize> = by_id.keys().map(|id| (*id, 0)).collect();
    for edge in edges {
        if !by_id.contains_key(edge.from.as_str()) || !by_id.contains_key(edge.to.as_str()) {
            return Err(refused(format!(
                "edge `{}` to `{}` names an unknown node",
                edge.from, edge.to
            )));
        }
        if edge.from == edge.to {
            return Err(refused(format!("node `{}` depends on itself", edge.from)));
        }
        incoming.entry(edge.to.as_str()).or_default().push(edge.from.as_str());
        if let Some(count) = pending.get_mut(edge.to.as_str()) {
            *count += 1;
        }
    }
    let mut ready: Vec<&str> =
        pending.iter().filter(|(_, count)| **count == 0).map(|(id, _)| *id).collect();
    let mut digests: BTreeMap<String, String> = BTreeMap::new();
    let mut outgoing: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for edge in edges {
        outgoing.entry(edge.from.as_str()).or_default().push(edge.to.as_str());
    }
    while let Some(id) = ready.pop() {
        let upstream_ids =
            antecedent_core::canonical_order::set(incoming.get(id).cloned().unwrap_or_default());
        let upstream: Vec<&str> =
            upstream_ids.iter().filter_map(|from| digests.get(*from).map(String::as_str)).collect();
        let digest = node_digest(by_id[id], &upstream);
        digests.insert(id.to_owned(), digest);
        for next in outgoing.get(id).into_iter().flatten() {
            if let Some(count) = pending.get_mut(next) {
                *count -= 1;
                if *count == 0 {
                    ready.push(next);
                }
            }
        }
    }
    if digests.len() != by_id.len() {
        return Err(refused("the node graph has a cycle"));
    }
    Ok(digests)
}

fn verify_graph(nodes: &[StudyNode], edges: &[NodeEdge]) -> Result<(), IoError> {
    let digests = node_digests(nodes, edges)?;
    for edge in edges {
        if digests.get(&edge.from) != Some(&edge.upstream_digest) {
            return Err(refused(format!(
                "edge from `{}` to `{}` does not carry the upstream node's digest",
                edge.from, edge.to
            )));
        }
    }
    Ok(())
}

fn check_shape(nodes: &[StudyNode], edges: &[NodeEdge]) -> Result<(), IoError> {
    let mut ids = BTreeSet::new();
    for node in nodes {
        if !ids.insert(node.id.as_str()) {
            return Err(refused(format!("node id `{}` is repeated", node.id)));
        }
    }
    for edge in edges {
        if !ids.contains(edge.from.as_str()) || !ids.contains(edge.to.as_str()) {
            return Err(refused(format!(
                "edge `{}` to `{}` names an unknown node",
                edge.from, edge.to
            )));
        }
        if edge.from == edge.to {
            return Err(refused(format!("node `{}` depends on itself", edge.from)));
        }
    }
    Ok(())
}

fn graph_wire(nodes: &[StudyNode], edges: &[NodeEdge], scheme: Option<&str>) -> GraphWire {
    GraphWire {
        digest_scheme: scheme.map(str::to_owned),
        nodes: nodes
            .iter()
            .map(|node| NodeWire {
                id: node.id.clone(),
                kind: node.kind.clone(),
                identity: node.identity.clone(),
                reference: match &node.source {
                    NodeSource::Embedded { .. } => None,
                    NodeSource::Reference { identity, requires } => Some(ReferenceWire {
                        identity: identity.clone(),
                        requires: requires.clone(),
                    }),
                },
                facts: node.facts.clone(),
                inspected: node.inspected.clone(),
            })
            .collect(),
        edges: edges
            .iter()
            .map(|edge| EdgeWire {
                from: edge.from.clone(),
                to: edge.to.clone(),
                upstream_digest: edge.upstream_digest.clone(),
            })
            .collect(),
    }
}

/// Write a compiled study.
///
/// # Errors
///
/// An empty invariant, an unknown or repeated role, a source that does not
/// rebuild, or a container encoding failure.
pub fn write(parts: StudyParts<'_>) -> Result<WrittenStudy, IoError> {
    write_parts(parts, StudyExtras::default(), None)
}

/// Write a saved study with its plan, seals, statements, nodes, node values and sources.
///
/// # Errors
/// As [`write`], and a repeated or invalid node, source or value id, an edge that does not
/// carry its upstream node's digest, a seal, statement or value for an unknown node, or an
/// embedded node with no bytes.
pub fn write_study(
    parts: StudyParts<'_>,
    extras: StudyExtras<'_>,
) -> Result<WrittenStudy, IoError> {
    write_parts(parts, extras, None)
}

/// A source body whose exact bytes were checked and whose table was rebuilt.
#[doc(hidden)]
pub struct VerifiedSourceBody {
    body: StudyBody,
    digest: [u8; 32],
    rows: u64,
    columns: u64,
}

impl VerifiedSourceBody {
    /// Validate the same source bytes that will be written and return their table for replay.
    ///
    /// # Errors
    /// The role, CBOR witness, names, contents or table shape are invalid.
    pub fn rebuild(body: StudyBody) -> Result<(Self, OwnedColumnarStorage), IoError> {
        if body.role != SOURCE_ROWS || body.names.is_empty() {
            return Err(refused("source rows need their variable names"));
        }
        let witness: SourceWitnessWire = from_cbor(&body.bytes)?;
        let storage = witness.to_storage(&body.names, &SourceWitnessLimits::default())?;
        let digest = storage.content_digest();
        let (rows, columns) = source_shape(&witness)?;
        Ok((Self { body, digest, rows, columns }, storage))
    }

    /// Write the already verified source beside the invariant and claim.
    ///
    /// # Errors
    /// The invariant, placement or container could not be written.
    pub fn write(&self, invariant: &[u8], claim: Option<&[u8]>) -> Result<WrittenStudy, IoError> {
        let parts = StudyParts { invariant, bodies: std::slice::from_ref(&self.body), claim };
        write_parts(parts, StudyExtras::default(), Some(self))
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "one pass writes the catalog, graph and generated sections in order"
)]
fn write_parts(
    parts: StudyParts<'_>,
    extras: StudyExtras<'_>,
    verified_source: Option<&VerifiedSourceBody>,
) -> Result<WrittenStudy, IoError> {
    if parts.invariant.is_empty() {
        return Err(refused("a compiled study needs its writer output"));
    }
    let mut entries = Vec::with_capacity(parts.bodies.len() + extras.sources.len());
    let mut inline: Vec<(String, &[u8])> = Vec::new();
    let mut roles = BTreeSet::new();
    let mut source_ids = BTreeSet::new();
    let bodies = parts
        .bodies
        .iter()
        .map(|body| (body, None))
        .chain(extras.sources.iter().map(|source| (&source.body, Some(source.id.as_str()))));
    for (body, source_id) in bodies {
        match source_id {
            None => admit_catalog_role(&mut roles, &body.role)?,
            Some(id) => {
                admit_id(&mut source_ids, "source", id)?;
                if !catalog_role::is_role(&body.role) {
                    return Err(refused(format!("unknown catalog role `{}`", body.role)));
                }
            }
        }
        if body.summary_only && body.role != RETAINED_SUMMARY {
            return Err(refused("summary-only retention is the retained summary"));
        }
        let placement = match &body.external_uri {
            None => PlacementWire::Inline,
            Some(uri) if uri.is_empty() => {
                return Err(refused("an external placement needs its URI"));
            }
            Some(uri) => PlacementWire::External { uri: uri.clone() },
        };
        let (content_digest, rows, columns) = if body.role == SOURCE_ROWS {
            if body.names.is_empty() {
                return Err(refused("source rows need their variable names"));
            }
            let (digest, rows, columns) = if let Some(verified) =
                verified_source.filter(|source| std::ptr::eq(body, &raw const source.body))
            {
                (verified.digest, verified.rows, verified.columns)
            } else {
                let witness = from_cbor(&body.bytes)?;
                let digest = witness_content_digest(&witness, &body.names)?;
                let (rows, columns) = source_shape(&witness)?;
                (digest, rows, columns)
            };
            (Some(antecedent_core::to_hex(&digest)), Some(rows), Some(columns))
        } else if !body.names.is_empty() {
            return Err(refused("variable names belong to source rows"));
        } else {
            (None, None, None)
        };
        if matches!(placement, PlacementWire::Inline) {
            let section = source_id.map_or_else(|| body_section(&body.role), source_section);
            inline.push((section, body.bytes.as_slice()));
        }
        entries.push(EntryWire {
            role: body.role.clone(),
            digest: antecedent_core::blake3_hex(&body.bytes),
            length: u64::try_from(body.bytes.len()).map_err(|_| IoError::TooLarge)?,
            placement,
            required: body.required,
            summary_only: body.summary_only,
            content_digest,
            rows,
            columns,
            names: body.names.clone(),
            source_id: source_id.map(str::to_owned),
        });
    }
    // Roles and source ids were admitted as distinct above, so a repeat here is a refusal,
    // never a tie.
    let entries = antecedent_core::canonical_order::by_unique_key(entries, |entry| {
        (entry.role.clone(), entry.source_id.clone().unwrap_or_default())
    })
    .map_err(|_| refused("a catalog role is repeated"))?;
    let plan_bytes = extras.plan.filter(|plan| !plan.is_empty());
    let mut generated: Vec<(String, Vec<u8>)> = Vec::new();
    let mut known_nodes = BTreeSet::new();
    for node in extras.nodes {
        known_nodes.insert(node.id.clone());
    }
    match extras.digest_scheme {
        None => verify_graph(extras.nodes, extras.edges)?,
        Some(_) => check_shape(extras.nodes, extras.edges)?,
    }
    for node in extras.nodes {
        if !valid_id(&node.id) {
            return Err(refused(format!(
                "node id `{}` is empty or holds a control character",
                node.id
            )));
        }
        if let NodeSource::Embedded { bytes } = &node.source {
            if bytes.is_empty() {
                return Err(refused(format!("embedded node `{}` has no bytes", node.id)));
            }
            generated.push((embedded_section(&node.id), bytes.clone()));
        }
    }
    if !extras.nodes.is_empty() {
        generated.push((
            GRAPH_SECTION.into(),
            to_cbor(&graph_wire(extras.nodes, extras.edges, extras.digest_scheme))?,
        ));
    }
    let mut seal_nodes = BTreeSet::new();
    for seal in extras.seals {
        if !seal_nodes.insert(seal.node.clone()) {
            return Err(refused(format!("node `{}` has two seals", seal.node)));
        }
    }
    known_nodes.extend(seal_nodes);
    if !extras.seals.is_empty() {
        generated.push((SEALS_SECTION.into(), to_cbor(&extras.seals.to_vec())?));
    }
    for statement in extras.statements {
        if !known_nodes.contains(&statement.node) {
            return Err(refused(format!("statement about unknown node `{}`", statement.node)));
        }
    }
    if !extras.statements.is_empty() {
        generated.push((STATEMENTS_SECTION.into(), to_cbor(&extras.statements.to_vec())?));
    }
    let mut value_ids = BTreeSet::new();
    for value in extras.values {
        admit_id(&mut value_ids, "node value", &value.id)?;
        if !known_nodes.contains(&value.id) {
            return Err(refused(format!("values for unknown node `{}`", value.id)));
        }
        generated.push((node_section(&value.id), value.bytes.clone()));
    }
    if let Some(plan) = plan_bytes {
        generated.push((PLAN_SECTION.into(), plan.to_vec()));
    }
    let generated = antecedent_core::canonical_order::multiset(generated);
    let inline = antecedent_core::canonical_order::multiset(inline);
    let catalog = to_cbor(&CatalogWire { version: CATALOG_VERSION, entries, estimate_bits: None })?;
    let count = 2 + usize::from(parts.claim.is_some()) + inline.len() + generated.len();
    let mut descriptors = Vec::with_capacity(count);
    let mut sections = Vec::with_capacity(count);
    for (id, bytes) in [(INVARIANT_SECTION, parts.invariant), (CATALOG_SECTION, catalog.as_slice())]
    {
        let (descriptor, stored) = section(id, bytes);
        descriptors.push(descriptor);
        sections.push(stored);
    }
    if let Some(claim) = parts.claim {
        let (descriptor, stored) = section(CLAIM_SECTION, claim);
        descriptors.push(descriptor);
        sections.push(stored);
    }
    for (id, bytes) in inline {
        let (descriptor, stored) = section(&id, bytes);
        descriptors.push(descriptor);
        sections.push(stored);
    }
    for (id, bytes) in &generated {
        let (descriptor, stored) = section(id, bytes);
        descriptors.push(descriptor);
        sections.push(stored);
    }
    let artifact = EncodedArtifact {
        manifest: ArtifactManifest {
            format_version: FORMAT,
            minimum_reader_version: FORMAT,
            artifact_kind: ArtifactKind::Other(KIND.into()),
            library_version: SemanticVersion::from_crate_version(env!("CARGO_PKG_VERSION"))?,
            artifact_id: ARTIFACT_ID.into(),
            sections: descriptors,
            provenance: ProvenanceWire { note: KIND.into() },
        },
        sections,
    };
    let mut bytes = Vec::new();
    artifact.write_to(&mut bytes)?;
    Ok(WrittenStudy { bytes, expected_identity: artifact_identity(parts.invariant).to_hex() })
}

fn section_data<'a>(artifact: &'a EncodedArtifact, id: &str) -> Option<&'a [u8]> {
    artifact.sections.iter().find(|section| section.id == id).map(|section| section.data.as_ref())
}

fn entry_bytes(
    artifact: &EncodedArtifact,
    entry: &EntryWire,
    resolve: &dyn Fn(&str) -> Option<Vec<u8>>,
) -> Result<Option<Vec<u8>>, IoError> {
    let inline =
        entry.source_id.as_deref().map_or_else(|| body_section(&entry.role), source_section);
    match &entry.placement {
        PlacementWire::Inline => match section_data(artifact, &inline) {
            Some(bytes) => Ok(Some(bytes.to_vec())),
            None => Err(refused(format!("inline role `{}` has no body section", entry.role))),
        },
        PlacementWire::External { uri } => {
            if uri.is_empty() {
                return Err(refused("an external placement needs its URI"));
            }
            if artifact.manifest.sections.iter().any(|section| section.id == inline) {
                return Err(refused(format!(
                    "external role `{}` also has an inline body",
                    entry.role
                )));
            }
            Ok(resolve(uri))
        }
    }
}

type AcceptedSource = (OwnedColumnarStorage, (u64, u64));

fn accept_bytes(entry: &EntryWire, bytes: &[u8]) -> Result<Option<AcceptedSource>, IoError> {
    let length = u64::try_from(bytes.len()).map_err(|_| IoError::TooLarge)?;
    if length != entry.length || antecedent_core::blake3_hex(bytes) != entry.digest {
        return Err(refused(format!("corrupt body for role `{}`", entry.role)));
    }
    if entry.role == SOURCE_ROWS {
        let Some(declared) = entry.content_digest.as_deref() else {
            return Err(refused("source rows declare no content digest"));
        };
        let Some(digest) = antecedent_core::digest_from_hex(declared) else {
            return Err(refused("source content digest is not 32 bytes"));
        };
        let witness: SourceWitnessWire = from_cbor(bytes)?;
        let storage = witness.to_storage(&entry.names, &SourceWitnessLimits::default())?;
        check_content_digest(storage.content_digest(), &digest)?;
        let (rows, columns) = source_shape(&witness)?;
        if entry.rows != Some(rows) || entry.columns != Some(columns) {
            return Err(refused("source shape does not match the catalog"));
        }
        return Ok(Some((storage, (rows, columns))));
    }
    if entry.content_digest.is_some() {
        return Err(refused(format!("role `{}` declares a source content digest", entry.role)));
    }
    Ok(None)
}

fn load_bound_claim(bytes: &[u8], invariant: &[u8]) -> Result<crate::AnalysisResultLoad, IoError> {
    let study = StudyInvariant::decode(invariant)?.ok_or_else(|| {
        refused("a sealed claim requires a study invariant with claim identities")
    })?;
    let claim = crate::load_analysis_result(bytes)?;
    let identities = claim
        .contract
        .as_ref()
        .filter(|contract| contract.claim.is_some() && claim.is_intact())
        .map(|contract| &contract.identities)
        .ok_or_else(|| refused("compiled study claim does not have an intact seal"))?;
    if identities.program != study.program {
        return Err(refused("sealed claim program does not match the study invariant"));
    }
    if identities.data_snapshot != study.data_snapshot {
        return Err(refused("sealed claim snapshot does not match the study invariant"));
    }
    Ok(claim)
}

fn retired_refusal() -> IoError {
    IoError::Refused {
        code: antecedent_core::reason_code!("invalid_argument"),
        message: format!(
            "{} a `{RETIRED_KIND}` container is no longer read; open it with the release that \
             wrote it and export the prepared study again, which writes a `{KIND}` container",
            antecedent_core::reason_details::compiled_study::RETIRED_FORMAT
        ),
    }
}

fn validate_container(artifact: &EncodedArtifact) -> Result<(), IoError> {
    if artifact.manifest.artifact_kind == ArtifactKind::Other(RETIRED_KIND.into()) {
        return Err(retired_refusal());
    }
    if artifact.manifest.artifact_kind != ArtifactKind::Other(KIND.into()) {
        return Err(IoError::Convert("not a compiled study".into()));
    }
    if artifact.manifest.format_version != FORMAT {
        return Err(IoError::UnsupportedFormat {
            major: artifact.manifest.format_version.major,
            minor: artifact.manifest.format_version.minor,
        });
    }
    let minimum = artifact.manifest.minimum_reader_version;
    if minimum.major > FORMAT.major
        || (minimum.major == FORMAT.major && minimum.minor > FORMAT.minor)
    {
        return Err(IoError::UnsupportedFormat { major: minimum.major, minor: minimum.minor });
    }
    Ok(())
}

fn invariant_section(artifact: &EncodedArtifact) -> Result<&[u8], IoError> {
    section_data(artifact, INVARIANT_SECTION)
        .ok_or_else(|| refused("compiled study has no invariant"))
}

fn invariant_identity_refusal(_: IoError) -> IoError {
    refused("expected identity does not match the program invariant")
}

struct OpenedExtras {
    plan: Option<Vec<u8>>,
    seals: Vec<SealWire>,
    statements: Vec<StatementWire>,
    nodes: Vec<StudyNode>,
    edges: Vec<NodeEdge>,
    node_values: BTreeMap<String, Vec<u8>>,
    digest_scheme: Option<String>,
}

fn read_extras(
    artifact: &EncodedArtifact,
    invariant: &[u8],
    consumers: &NodeConsumer<'_>,
) -> Result<OpenedExtras, IoError> {
    let plan = section_data(artifact, PLAN_SECTION).map(<[u8]>::to_vec);
    if plan.is_some() {
        match StudyInvariant::decode(invariant)? {
            Some(study) if study.plan_schema != 0 => {}
            _ => {
                return Err(refused("a saved plan needs its plan-schema version in the invariant"));
            }
        }
    }
    let seals: Vec<SealWire> = match section_data(artifact, SEALS_SECTION) {
        Some(bytes) => from_cbor(bytes)?,
        None => Vec::new(),
    };
    let statements: Vec<StatementWire> = match section_data(artifact, STATEMENTS_SECTION) {
        Some(bytes) => from_cbor(bytes)?,
        None => Vec::new(),
    };
    let mut nodes = Vec::new();
    let mut edges = Vec::new();
    let mut digest_scheme = None;
    if let Some(bytes) = section_data(artifact, GRAPH_SECTION) {
        let graph: GraphWire = from_cbor(bytes)?;
        digest_scheme.clone_from(&graph.digest_scheme);
        for wire in graph.nodes {
            let source = if let Some(reference) = wire.reference {
                {
                    if section_data(artifact, &embedded_section(&wire.id)).is_some() {
                        return Err(refused(format!(
                            "reference node `{}` also holds an embedded artifact",
                            wire.id
                        )));
                    }
                    NodeSource::Reference {
                        identity: reference.identity,
                        requires: reference.requires,
                    }
                }
            } else {
                {
                    let held =
                        section_data(artifact, &embedded_section(&wire.id)).ok_or_else(|| {
                            refused(format!("embedded node `{}` has no artifact section", wire.id))
                        })?;
                    let recomputed =
                        consumers(&wire.kind, &wire.identity, held).ok_or_else(|| {
                            refused(format!(
                                "no consumer is registered for the embedded kind `{}`",
                                wire.kind
                            ))
                        })??;
                    if recomputed != wire.identity {
                        return Err(refused(format!(
                            "embedded node `{}` recomputes another identity than it declares",
                            wire.id
                        )));
                    }
                    NodeSource::Embedded { bytes: held.to_vec() }
                }
            };
            nodes.push(StudyNode {
                id: wire.id,
                kind: wire.kind,
                identity: wire.identity,
                source,
                facts: wire.facts,
                inspected: wire.inspected,
            });
        }
        edges = graph
            .edges
            .into_iter()
            .map(|edge| NodeEdge {
                from: edge.from,
                to: edge.to,
                upstream_digest: edge.upstream_digest,
            })
            .collect();
        match digest_scheme {
            None => verify_graph(&nodes, &edges)?,
            Some(_) => check_shape(&nodes, &edges)?,
        }
    }
    let mut known: BTreeSet<&str> = nodes.iter().map(|node| node.id.as_str()).collect();
    known.extend(seals.iter().map(|seal| seal.node.as_str()));
    if statements.iter().any(|statement| !known.contains(statement.node.as_str())) {
        return Err(refused("a statement is about a node the study does not hold"));
    }
    let mut node_values = BTreeMap::new();
    for section in &artifact.manifest.sections {
        if let Some(id) = section.id.strip_prefix("study.node.") {
            let bytes = section_data(artifact, &section.id).unwrap_or_default();
            if !known.contains(id) {
                return Err(refused(format!("values for unknown node `{id}`")));
            }
            node_values.insert(id.to_owned(), bytes.to_vec());
        }
    }
    Ok(OpenedExtras { plan, seals, statements, nodes, edges, node_values, digest_scheme })
}

fn open_bound_study(
    artifact: &EncodedArtifact,
    invariant: &[u8],
    resolve: &dyn Fn(&str) -> Option<Vec<u8>>,
    caller_supplied: bool,
    consumers: &NodeConsumer<'_>,
) -> Result<(OpenedStudy, Option<OwnedColumnarStorage>), IoError> {
    let (opened, storage) =
        open_bound_study_inner(artifact, invariant, resolve, caller_supplied, consumers)?;
    check_family_binding(&opened)?;
    Ok((opened, storage))
}

/// The program identity of a study that wraps one per-family artifact.
fn family_program(kind: &str, identity: &str) -> [u8; 32] {
    antecedent_core::digest_from_hex(&antecedent_core::blake3_hex(
        format!("{kind}\0{identity}").as_bytes(),
    ))
    .unwrap_or([0; 32])
}

/// A wrapped family artifact names its kind and identity in the node; the retained invariant
/// covers both, so the node cannot be edited without the retained expectation failing.
fn check_family_binding(opened: &OpenedStudy) -> Result<(), IoError> {
    let Some(node) = family_node(opened) else { return Ok(()) };
    let Some(invariant) = StudyInvariant::decode(&opened.invariant)? else { return Ok(()) };
    if invariant.program != family_program(&node.kind, &node.identity) {
        return Err(refused(
            "the wrapped artifact's kind or identity is not the one the retained invariant covers",
        ));
    }
    Ok(())
}

fn open_bound_study_inner(
    artifact: &EncodedArtifact,
    invariant: &[u8],
    resolve: &dyn Fn(&str) -> Option<Vec<u8>>,
    caller_supplied: bool,
    consumers: &NodeConsumer<'_>,
) -> Result<(OpenedStudy, Option<OwnedColumnarStorage>), IoError> {
    let catalog_bytes = section_data(artifact, CATALOG_SECTION)
        .ok_or_else(|| refused("compiled study has no catalog"))?;
    let catalog: CatalogWire = from_cbor(catalog_bytes)?;
    if catalog.version != CATALOG_VERSION {
        return Err(IoError::UnsupportedVersion { version: u32::from(catalog.version) });
    }
    let mut roles = BTreeSet::new();
    let mut source_ids = BTreeSet::new();
    let mut source_names = None;
    for entry in &catalog.entries {
        match entry.source_id.as_deref() {
            None => {
                admit_catalog_role(&mut roles, &entry.role)?;
                if entry.role == SOURCE_ROWS {
                    source_names = Some(entry.names.clone());
                }
            }
            Some(id) => {
                admit_id(&mut source_ids, "source", id)?;
                if !catalog_role::is_role(&entry.role) {
                    return Err(refused(format!("unknown catalog role `{}`", entry.role)));
                }
            }
        }
    }
    let claim = match section_data(artifact, CLAIM_SECTION) {
        None => None,
        Some(claim) => Some(load_bound_claim(claim, invariant)?),
    };
    let mut unresolved = Vec::new();
    let mut bodies = BTreeMap::new();
    let mut sources = BTreeMap::new();
    let mut summary_only = false;
    let mut callback = false;
    let mut source = None;
    let mut source_dimensions = None;
    for entry in &catalog.entries {
        if entry.summary_only {
            summary_only = true;
        }
        if entry.role == catalog_role::CALLBACK_DECLARATION
            || entry.role == catalog_role::CALLBACK_OUTPUT
        {
            callback = true;
        }
        if let Some(resolved) = entry_bytes(artifact, entry, resolve)? {
            let accepted = accept_bytes(entry, &resolved)?;
            if let Some(id) = entry.source_id.as_ref() {
                {
                    sources.insert(id.clone(), resolved);
                }
            } else {
                {
                    if let Some((storage, dimensions)) = accepted {
                        source = Some(storage);
                        source_dimensions = Some(dimensions);
                    }
                    bodies.insert(entry.role.clone(), resolved);
                }
            }
        } else if entry.required
            && let PlacementWire::External { uri } = &entry.placement
        {
            unresolved.push(UnresolvedBody { role: entry.role.clone(), uri: Some(uri.clone()) });
        }
    }
    let extras = read_extras(artifact, invariant, consumers)?;
    let refit_refused = summary_only.then(|| "summary-only".to_owned());
    let callback_live = callback && caller_supplied;
    let layer5_bytes = if unresolved.is_empty() {
        source_dimensions.map(|(rows, columns)| layer5_quote(rows, columns)).transpose()?
    } else {
        None
    };
    Ok((
        OpenedStudy {
            resumable: false,
            unresolved,
            layer5_bytes,
            estimate: None,
            claim,
            refit_refused,
            callback_requires_caller: callback,
            callback_live,
            invariant: invariant.to_vec(),
            source_names,
            bodies,
            plan: extras.plan,
            seals: extras.seals,
            statements: extras.statements,
            nodes: extras.nodes,
            edges: extras.edges,
            node_values: extras.node_values,
            sources,
            digest_scheme: extras.digest_scheme,
        },
        source,
    ))
}

/// Admit `bytes` only when `retained` is the invariant's artifact identity.
///
/// The container's own digest is a different value. This binds the invariant
/// before decoding the catalog or claim or resolving bodies.
///
/// # Errors
///
/// As [`open`]. A retained identity that is not the invariant is
/// `expected identity does not match the program invariant`.
pub fn open_expecting(
    bytes: &[u8],
    retained: &RetainedArtifactIdentity,
    resolve: &dyn Fn(&str) -> Option<Vec<u8>>,
    caller_supplied: bool,
) -> Result<OpenedStudy, IoError> {
    open_expecting_with_source(bytes, retained, resolve, caller_supplied).map(|(opened, _)| opened)
}

/// Open under the retained invariant and return the validated source for estimator replay.
///
/// # Errors
/// As [`open_expecting`].
#[doc(hidden)]
pub fn open_expecting_with_source(
    bytes: &[u8],
    retained: &RetainedArtifactIdentity,
    resolve: &dyn Fn(&str) -> Option<Vec<u8>>,
    caller_supplied: bool,
) -> Result<(OpenedStudy, Option<OwnedColumnarStorage>), IoError> {
    let artifact = EncodedArtifact::read_from(bytes)?;
    open_expecting_artifact(&artifact, retained, resolve, caller_supplied, &no_consumer)
}

fn open_expecting_artifact(
    artifact: &EncodedArtifact,
    retained: &RetainedArtifactIdentity,
    resolve: &dyn Fn(&str) -> Option<Vec<u8>>,
    caller_supplied: bool,
    consumers: &NodeConsumer<'_>,
) -> Result<(OpenedStudy, Option<OwnedColumnarStorage>), IoError> {
    let invariant = invariant_section(artifact)?;
    bind_retained_artifact(invariant, retained).map_err(invariant_identity_refusal)?;
    validate_container(artifact)?;
    open_bound_study(artifact, invariant, resolve, caller_supplied, consumers)
}

/// Open under the retained invariant with the family consumers that verify embedded nodes, and
/// with the byte bounds `ctx` admits (its memory limit, or the untrusted default when it sets
/// none).
///
/// An embedded node is read only when `consumers` recomputes the identity it declares.
///
/// # Errors
/// As [`open_expecting`], and an embedded node with no consumer or another identity.
pub fn open_expecting_in(
    bytes: &[u8],
    retained: &RetainedArtifactIdentity,
    resolve: &dyn Fn(&str) -> Option<Vec<u8>>,
    caller_supplied: bool,
    ctx: &antecedent_core::ExecutionContext,
    consumers: &NodeConsumer<'_>,
) -> Result<OpenedStudy, IoError> {
    let limits = crate::container::ContainerLimits::for_byte_ceiling(
        crate::artifact_admission::artifact_byte_ceiling(ctx),
    );
    open_expecting_within(bytes, retained, resolve, caller_supplied, &limits, consumers)
}

/// [`open_expecting_in`] under explicit container bounds, for a caller that holds the byte
/// ceiling but no context (the ambient ceiling is
/// [`crate::artifact_admission::artifact_byte_ceiling_ambient`]).
///
/// # Errors
/// As [`open_expecting_in`]; a bound exceeded is [`IoError::TooLarge`].
pub fn open_expecting_within(
    bytes: &[u8],
    retained: &RetainedArtifactIdentity,
    resolve: &dyn Fn(&str) -> Option<Vec<u8>>,
    caller_supplied: bool,
    limits: &crate::container::ContainerLimits,
    consumers: &NodeConsumer<'_>,
) -> Result<OpenedStudy, IoError> {
    let artifact = EncodedArtifact::read_from_with_limits(bytes, limits)?;
    open_expecting_artifact(&artifact, retained, resolve, caller_supplied, consumers)
        .map(|(opened, _)| opened)
}

/// Open a compiled study.
///
/// `expected_identity` is the digest [`write`] returned: the invariant's
/// artifact identity, not the container's. `resolve` supplies bytes for an
/// external URI and returns `None` when it cannot. `caller_supplied` is the
/// live callback object; the study does not store one.
///
/// # Errors
///
/// A container that is not this kind, an expectation that is not the invariant’s
/// digest, or a resolved body whose length, digest, or source content digest fails.
pub fn open(
    bytes: &[u8],
    expected_identity: &str,
    resolve: &dyn Fn(&str) -> Option<Vec<u8>>,
    caller_supplied: bool,
) -> Result<OpenedStudy, IoError> {
    open_with_source(bytes, expected_identity, resolve, caller_supplied).map(|(opened, _)| opened)
}

/// Open under the named invariant and return the validated source for estimator replay.
///
/// # Errors
/// As [`open`].
#[doc(hidden)]
pub fn open_with_source(
    bytes: &[u8],
    expected_identity: &str,
    resolve: &dyn Fn(&str) -> Option<Vec<u8>>,
    caller_supplied: bool,
) -> Result<(OpenedStudy, Option<OwnedColumnarStorage>), IoError> {
    let artifact = EncodedArtifact::read_from(bytes)?;
    validate_container(&artifact)?;
    let invariant = invariant_section(&artifact)?;
    let retained = RetainedArtifactIdentity::from_hex(expected_identity)
        .map_err(invariant_identity_refusal)?;
    bind_retained_artifact(invariant, &retained).map_err(invariant_identity_refusal)?;
    open_bound_study(&artifact, invariant, resolve, caller_supplied, &no_consumer)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog_role::{
        CALLBACK_DECLARATION, CALLBACK_OUTPUT, DISCOVERY_STATISTICS, FROZEN_SCORES, KIND_INVENTORY,
        POSTERIOR_DRAWS, PROVIDER_PAYLOAD, SPILL,
    };
    use crate::policy_program_artifact::{POLICY_PROGRAM_MAGIC, decode_policy_program};
    use crate::provider_envelope::is_provider_envelope;
    use crate::staleness_artifact::{STALENESS_BASELINE_MAGIC, StalenessBaselineWire};
    use antecedent_data::column::{Float64Column, ValidityBitmap};
    use antecedent_data::{OwnedColumn, OwnedColumnarStorage};

    fn none(_: &str) -> Option<Vec<u8>> {
        None
    }

    fn witness(columns: &[&[f64]], names: &[&str]) -> (Vec<u8>, Vec<String>) {
        let rows = columns[0].len();
        let mut built = Vec::new();
        for (index, values) in columns.iter().enumerate() {
            let column = Float64Column::new(
                antecedent_core::VariableId::from_raw(u32::try_from(index).unwrap()),
                std::sync::Arc::<[f64]>::from(*values),
                ValidityBitmap::all_valid(rows),
            )
            .unwrap();
            built.push(OwnedColumn::Float64(column));
        }
        let mut schema = antecedent_core::CausalSchemaBuilder::new();
        for name in names {
            schema
                .add_variable(
                    std::sync::Arc::<str>::from(*name),
                    antecedent_core::ValueType::Continuous,
                    antecedent_core::SmallRoleSet::empty(),
                    None,
                    None,
                    antecedent_core::MeasurementSpec::default(),
                )
                .unwrap();
        }
        let storage =
            OwnedColumnarStorage::try_new(schema.build().unwrap(), built, None, None).unwrap();
        let wire = SourceWitnessWire::from_storage(&storage).unwrap();
        (to_cbor(&wire).unwrap(), names.iter().map(|name| (*name).to_owned()).collect())
    }

    fn source_body() -> StudyBody {
        let (bytes, names) = witness(&[&[1.0, 3.0], &[0.0, 2.0]], &["y", "t"]);
        StudyBody {
            role: SOURCE_ROWS.into(),
            bytes,
            external_uri: None,
            required: true,
            summary_only: false,
            names,
        }
    }

    #[test]
    fn matching_bodies_requote_layer_five_without_an_estimator() {
        let body = source_body();
        let invariant = b"writer-output-\xff".to_vec();
        let written = write(StudyParts {
            invariant: &invariant,
            bodies: std::slice::from_ref(&body),
            claim: None,
        })
        .unwrap();
        assert!(written.bytes.starts_with(b"CAUSAL\0\0"));
        let opened = open(&written.bytes, &written.expected_identity, &none, false).unwrap();
        assert!(!opened.resumable);
        assert!(opened.unresolved.is_empty());
        assert_eq!(opened.invariant, invariant);
        assert_eq!(opened.estimate, None);
        assert_eq!(opened.layer5_bytes, Some(layer5_quote(2, 2).unwrap()));
        assert_eq!(opened.bodies.get(SOURCE_ROWS), Some(&body.bytes));
    }

    #[test]
    fn an_unresolved_required_body_is_not_resumable() {
        let mut body = source_body();
        body.external_uri = Some("memory://source".into());
        let invariant = b"invariant".to_vec();
        let written =
            write(StudyParts { invariant: &invariant, bodies: &[body.clone()], claim: None })
                .unwrap();
        let opened = open(&written.bytes, &written.expected_identity, &none, false).unwrap();
        assert!(!opened.resumable);
        assert_eq!(opened.unresolved.len(), 1);
        assert_eq!(opened.unresolved[0].uri.as_deref(), Some("memory://source"));
        assert!(opened.estimate.is_none());
        assert!(opened.layer5_bytes.is_none());
        let resolve = |uri: &str| (uri == "memory://source").then(|| source_body().bytes);
        let resumed = open(&written.bytes, &written.expected_identity, &resolve, false).unwrap();
        assert!(!resumed.resumable);
        assert_eq!(resumed.estimate, None);

        body.required = false;
        let optional =
            write(StudyParts { invariant: &invariant, bodies: &[body], claim: None }).unwrap();
        let unopened = open(&optional.bytes, &optional.expected_identity, &none, false).unwrap();
        assert!(unopened.unresolved.is_empty());
        assert!(unopened.bodies.is_empty());
        assert!(unopened.layer5_bytes.is_none());
    }

    #[test]
    fn a_mismatched_expectation_or_a_corrupt_body_is_refused() {
        let body = source_body();
        let written = write(StudyParts {
            invariant: b"invariant",
            bodies: std::slice::from_ref(&body),
            claim: None,
        })
        .unwrap();
        let wrong = open(&written.bytes, &"00".repeat(32), &none, false).unwrap_err();
        assert!(wrong.to_string().contains("expected identity"), "{wrong}");
        let container = artifact_identity(&written.bytes).to_hex();
        assert_ne!(container, written.expected_identity);
        let as_container = open(&written.bytes, &container, &none, false).unwrap_err();
        assert!(as_container.to_string().contains("expected identity"), "{as_container}");
        let retained = crate::retained_artifact::RetainedArtifactIdentity::from_hex(
            &written.expected_identity,
        )
        .unwrap();
        let bound = open_expecting(&written.bytes, &retained, &none, false).unwrap();
        assert_eq!(bound.invariant, b"invariant");
        let container_id =
            crate::retained_artifact::RetainedArtifactIdentity::of_bytes(&written.bytes);
        let bound_container =
            open_expecting(&written.bytes, &container_id, &none, false).unwrap_err();
        assert!(bound_container.to_string().contains("expected identity"), "{bound_container}");
        let mut external = body;
        external.external_uri = Some("memory://source".into());
        let written =
            write(StudyParts { invariant: b"invariant", bodies: &[external], claim: None })
                .unwrap();
        let mut corrupt = source_body().bytes;
        let last = corrupt.len() - 1;
        corrupt[last] ^= 0x01;
        let resolve = |_: &str| Some(corrupt.clone());
        let error = open(&written.bytes, &written.expected_identity, &resolve, false).unwrap_err();
        assert!(error.to_string().contains("corrupt body"), "{error}");
    }

    #[test]
    fn a_source_content_digest_mismatch_is_refused() {
        let (bytes, names) = witness(&[&[1.0, 3.0]], &["y"]);
        let digest = source_content_digest(&bytes, &names).unwrap();
        let mut wrong = digest;
        wrong[0] ^= 0x01;
        let error = accept_source_body(&bytes, &names, &wrong).unwrap_err();
        assert!(error.to_string().contains("content digest"), "{error}");
    }

    #[test]
    fn summary_only_refuses_refit_and_a_callback_needs_its_caller() {
        let source = source_body();
        let summary = StudyBody {
            role: RETAINED_SUMMARY.into(),
            bytes: b"summary".to_vec(),
            external_uri: None,
            required: true,
            summary_only: true,
            names: Vec::new(),
        };
        let callback = StudyBody {
            role: CALLBACK_DECLARATION.into(),
            bytes: b"declaration".to_vec(),
            external_uri: None,
            required: true,
            summary_only: false,
            names: Vec::new(),
        };
        let output = StudyBody {
            role: CALLBACK_OUTPUT.into(),
            bytes: b"output-word".to_vec(),
            external_uri: None,
            required: true,
            summary_only: false,
            names: Vec::new(),
        };
        let written = write(StudyParts {
            invariant: b"invariant",
            bodies: &[source, summary, callback, output],
            claim: None,
        })
        .unwrap();
        let opened = open(&written.bytes, &written.expected_identity, &none, false).unwrap();
        assert!(!opened.resumable);
        assert_eq!(opened.refit_refused.as_deref(), Some("summary-only"));
        assert!(opened.callback_requires_caller);
        assert!(!opened.callback_live);
        assert_eq!(opened.estimate, None);
        let live = open(&written.bytes, &written.expected_identity, &none, true).unwrap();
        assert!(live.callback_live);
        assert!(!live.resumable);
    }

    #[test]
    fn catalog_entries_decode_in_role_order() {
        let bodies = [
            StudyBody {
                role: SPILL.into(),
                bytes: b"spill-rows".to_vec(),
                external_uri: None,
                required: true,
                summary_only: false,
                names: Vec::new(),
            },
            StudyBody {
                role: FROZEN_SCORES.into(),
                bytes: b"frozen".to_vec(),
                external_uri: None,
                required: true,
                summary_only: false,
                names: Vec::new(),
            },
        ];
        let written =
            write(StudyParts { invariant: b"invariant", bodies: &bodies, claim: None }).unwrap();
        let artifact = EncodedArtifact::read_from(written.bytes.as_slice()).unwrap();
        let catalog: CatalogWire =
            from_cbor(section_data(&artifact, CATALOG_SECTION).unwrap()).unwrap();
        let roles: Vec<&str> = catalog.entries.iter().map(|entry| entry.role.as_str()).collect();
        assert_eq!(roles, vec![FROZEN_SCORES, SPILL]);
    }

    #[test]
    fn duplicate_catalog_roles_refuse_before_resolving_bodies() {
        let mut body = source_body();
        body.external_uri = Some("memory://source".into());
        let duplicate = [body.clone(), body];
        let message = format!("catalog role `{SOURCE_ROWS}` is repeated");
        let write_error =
            write(StudyParts { invariant: b"invariant", bodies: &duplicate, claim: None })
                .unwrap_err();
        assert!(write_error.to_string().contains(&message), "{write_error}");
        let written =
            write(StudyParts { invariant: b"invariant", bodies: &duplicate[..1], claim: None })
                .unwrap();
        let mut artifact = EncodedArtifact::read_from(written.bytes.as_slice()).unwrap();
        let mut catalog: CatalogWire =
            from_cbor(section_data(&artifact, CATALOG_SECTION).unwrap()).unwrap();
        catalog.entries.push(catalog.entries[0].clone());
        let index = artifact.sections.iter().position(|item| item.id == CATALOG_SECTION).unwrap();
        (artifact.manifest.sections[index], artifact.sections[index]) =
            section(CATALOG_SECTION, &to_cbor(&catalog).unwrap());
        let mut bytes = Vec::new();
        artifact.write_to(&mut bytes).unwrap();
        let resolve = |_: &str| panic!("duplicate roles must refuse before resolution");
        let error = open(&bytes, &written.expected_identity, &resolve, false).unwrap_err();
        assert!(error.to_string().contains(&message), "{error}");
    }

    #[test]
    fn moved_continuation_roles_round_trip() {
        let roles = [
            FROZEN_SCORES,
            POSTERIOR_DRAWS,
            DISCOVERY_STATISTICS,
            SPILL,
            PROVIDER_PAYLOAD,
            CALLBACK_OUTPUT,
        ];
        let bodies: Vec<StudyBody> = roles
            .into_iter()
            .map(|role| StudyBody {
                role: role.into(),
                bytes: format!("payload-{role}").into_bytes(),
                external_uri: None,
                required: true,
                summary_only: false,
                names: Vec::new(),
            })
            .collect();
        let written =
            write(StudyParts { invariant: b"invariant", bodies: &bodies, claim: None }).unwrap();
        let opened = open(&written.bytes, &written.expected_identity, &none, true).unwrap();
        assert!(!opened.resumable);
        for body in &bodies {
            assert_eq!(opened.bodies.get(&body.role), Some(&body.bytes));
        }
    }

    #[test]
    fn family_artifact_round_trips_through_the_container() {
        let written = wrap_family_artifact("demo_kind", "demo-id", b"payload").unwrap();
        let opened = open_family_artifact(&written.bytes, "demo_kind").unwrap();
        assert_eq!(opened.kind, "demo_kind");
        assert_eq!(opened.identity, "demo-id");
        assert_eq!(opened.bytes, b"payload");
        let invariant = family_invariant("demo_kind", "demo-id").unwrap();
        assert_eq!(
            RetainedArtifactIdentity::of_bytes(&invariant).to_hex(),
            written.expected_identity
        );
    }

    #[test]
    fn family_artifact_expecting_binds_the_retained_invariant() {
        let written = wrap_family_artifact("demo_kind", "demo-id", b"payload").unwrap();
        let retained = RetainedArtifactIdentity::from_hex(&written.expected_identity).unwrap();
        assert!(open_family_artifact_expecting(&written.bytes, "demo_kind", &retained).is_ok());
        let other = RetainedArtifactIdentity::of_bytes(b"other");
        assert!(open_family_artifact_expecting(&written.bytes, "demo_kind", &other).is_err());
        let loaded: Result<usize, IoError> =
            load_family_expecting(&written.bytes, &retained, |bytes| Ok(bytes.len()));
        assert_eq!(loaded, Ok(written.bytes.len()));
        let bare: Result<(), IoError> = load_family_expecting(
            b"bare bytes",
            &RetainedArtifactIdentity::of_bytes(b"bare bytes"),
            |_| Ok(()),
        );
        let error = bare.unwrap_err();
        assert!(
            error
                .to_string()
                .contains(antecedent_core::reason_details::compiled_study::RETIRED_FORMAT),
            "{error}"
        );
    }

    #[test]
    fn exported_family_bytes_open_with_their_content_identity() {
        let container = export_family_artifact("demo_kind", &["seal"], b"payload").unwrap();
        let opened = open_family_artifact(&container, "demo_kind").unwrap();
        assert_eq!(opened.bytes, b"payload");
        assert_eq!(opened.identity, "\"seal\"");
        let pair = export_family_artifact("demo_kind", &["a", "b"], b"payload").unwrap();
        assert_eq!(open_family_artifact(&pair, "demo_kind").unwrap().identity, "[\"a\",\"b\"]");
    }

    #[test]
    fn family_artifact_kind_reads_the_node_and_never_recognises_bare_bytes() {
        let written = wrap_family_artifact("demo_kind", "demo-id", b"payload").unwrap();
        assert_eq!(family_artifact_kind(&written.bytes).as_deref(), Some("demo_kind"));
        assert_eq!(family_artifact_kind(b"payload"), None);
    }

    #[test]
    fn family_artifact_of_another_kind_is_refused() {
        let written = wrap_family_artifact("demo_kind", "demo-id", b"payload").unwrap();
        let error = open_family_artifact(&written.bytes, "other_kind").unwrap_err();
        assert!(error.to_string().contains("other_kind"), "{error}");
    }

    #[test]
    fn bare_family_bytes_are_refused_as_the_retired_format() {
        let error = open_family_artifact(b"ANTFAMILY bare bytes", "demo_kind").unwrap_err();
        assert!(
            error
                .to_string()
                .contains(antecedent_core::reason_details::compiled_study::RETIRED_FORMAT),
            "{error}"
        );
    }

    #[test]
    fn family_artifact_with_a_tampered_invariant_is_refused() {
        let invariant = family_invariant("demo_kind", "another-id").unwrap();
        let nodes =
            [StudyNode::embedded(FAMILY_NODE_ID, "demo_kind".to_owned(), "demo-id", vec![1])];
        let written = write_study(
            StudyParts { invariant: &invariant, bodies: &[], claim: None },
            StudyExtras { nodes: &nodes, ..StudyExtras::default() },
        )
        .unwrap();
        assert!(open_family_artifact(&written.bytes, "demo_kind").is_err());
    }

    #[test]
    fn legacy_magics_are_not_a_compiled_study_and_still_identify() {
        assert!(open(b"ANTSPILL rest", "00", &none, false).is_err());
        assert!(crate::external_callback_artifact::ExternalCallbackArtifact::recognizes(
            b"ANTCALLBACK1\x00"
        ));
        assert!(is_provider_envelope(b"ANTEPROV2\0\0\0"));
        let staleness = StalenessBaselineWire::consume(STALENESS_BASELINE_MAGIC).unwrap_err();
        assert!(!staleness.to_string().contains("not a staleness baseline"), "{staleness}");
        assert_ne!(decode_policy_program(POLICY_PROGRAM_MAGIC), Err(IoError::BadMagic));
        assert!(KIND_INVENTORY.iter().any(|row| {
            row.kind == "frozen_scores_v1" && row.continuation == Some(FROZEN_SCORES)
        }));
        assert!(KIND_INVENTORY.iter().any(|row| {
            row.kind == "analysis_result" && row.continuation.is_none() && row.producer.is_none()
        }));
        assert!(
            KIND_INVENTORY
                .iter()
                .any(|row| row.kind == "ANTSPILL" && row.continuation == Some(SPILL))
        );
        assert!(
            KIND_INVENTORY
                .iter()
                .any(|row| { row.kind == "learned_trial" && row.continuation.is_none() })
        );
        let moved: Vec<_> =
            KIND_INVENTORY.iter().filter(|row| row.continuation.is_some()).collect();
        assert!(moved.len() >= 9, "{}", moved.len());
    }
}
