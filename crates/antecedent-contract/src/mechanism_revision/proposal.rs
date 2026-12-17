//! Revision proposals read from a discovered structure.
//!
//! A discovery returns a structure over named variables. The live mechanisms of a lineage
//! hold parent coordinates. [`propose_revisions`] compares the two, pair by pair, and returns
//! *proposals*: values with an identity and no standing. A proposal is never a version. It
//! becomes one only when its coordinates are given numbers and passed to an existing lineage
//! operation, which records the evidence memberships and the open identification.
//!
//! The module is the rules layer: it reads declarations and marks and computes no statistic.
//!
//! * a directed edge the live mechanisms lack proposes an added parent; a live parent edge the
//!   structure lacks proposes a removed parent; a reversed edge proposes a reversal that
//!   changes both endpoints;
//! * an edge undirected in the equivalence class keeps the live orientation and proposes the
//!   other (or, when the pair is not live, each orientation, marked as members of one class);
//! * a bidirected edge proposes a shared latent cause and reports the confounding;
//! * an edge with a circle endpoint, a conflict, one the search did not settle, an absence a
//!   bounded search cannot establish and an orientation read under a conflict propose nothing
//!   and are reported as unresolved structure;
//! * a structure with a lagged node is refused, because a composition holds one mechanism per
//!   variable and requires a parent and its producer to share a horizon.
//!
//! Every proposal is a structural revision and so classifies as needing re-identification; a
//! proposal never claims a coefficient, so a discovery never proposes a refit.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::{BTreeMap, BTreeSet};

use antecedent_core::{CanonicalWriter, SemanticDigest, canonical_order};

use super::classify::{RevisionClassification, classify_revision};
use super::lineage::{MECHANISM_REVISION_VERSION, MechanismVersionId, RevisionContext, refuse};
use super::obligations::{
    IdentificationObligation, UnresolvedRevisionIssue, declaration_obligations,
};
use super::{MechanismRevisionRefusal, Refusals};
use crate::evidence_ledger::SourceId;
use crate::mechanism_composition::{LatentCauseDeclaration, MechanismDeclaration};
use crate::quantity::ScientificQuantity;

const PROPOSAL_TAG: &str = "antecedent.mechanism_revision.proposal";
const REPORT_TAG: &str = "antecedent.mechanism_revision.proposal_report";

/// An endpoint mark of a discovered edge.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[non_exhaustive]
pub enum DiscoveredMark {
    /// A tail.
    Tail,
    /// An arrowhead.
    Arrow,
    /// A circle: not determined by the equivalence class.
    Circle,
    /// Conflicting orientation evidence.
    Conflict,
}

impl DiscoveredMark {
    /// The mark a discovery reports as text (`tail`, `arrow`, `circle`, `conflict`).
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "tail" => Some(Self::Tail),
            "arrow" => Some(Self::Arrow),
            "circle" => Some(Self::Circle),
            "conflict" => Some(Self::Conflict),
            _ => None,
        }
    }
}

/// One end of a discovered edge: a variable at a lag (zero is contemporaneous) and the mark
/// the edge carries at it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DiscoveredEndpoint {
    /// Stable variable identity, as the lineage's quantities name it.
    pub variable_id: String,
    /// Lag of the node; zero for a static or contemporaneous node.
    pub lag: u32,
    /// The mark at this end.
    pub mark: DiscoveredMark,
}

/// A marked edge between two discovered nodes. `tail` at `a` and `arrow` at `b` is `a -> b`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DiscoveredEdge {
    /// One end.
    pub a: DiscoveredEndpoint,
    /// The other end.
    pub b: DiscoveredEndpoint,
    /// Whether the search settled the adjacency (a definite edge, not a search state).
    pub settled: bool,
}

/// A discovered structure in the neutral form the proposals read: the searched variables, the
/// marked edges and what the search itself says about its completeness.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct DiscoveredStructureView {
    /// Every variable the search covered.
    pub variables: Vec<String>,
    /// The marked edges.
    pub edges: Vec<DiscoveredEdge>,
    /// A bound left the search incomplete or removed an unseparated adjacency: an absence does
    /// not establish a missing edge.
    pub search_incomplete: bool,
    /// Orientation evidence conflicted: an orientation read from the structure is not settled.
    pub orientation_conflict: bool,
    /// The population the discovery ran in, when it is not the population of the live
    /// mechanisms; proposals then are specializations to that population.
    pub population_id: Option<String>,
}

/// What a discovered equivalence class says about a set of oriented edges.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[non_exhaustive]
pub enum ClassVerdict {
    /// A graph of the class has every one of the orientations.
    Member,
    /// No graph of the class has all of them together: orienting the edges so would depart from
    /// the discovered class (a new unshielded collider or a cycle).
    Outside,
    /// The discovered structure is not an equivalence class of directed graphs, or the class
    /// could not be searched within its bounds, so membership is not decided.
    Undecided,
}

impl ClassVerdict {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Member => "member",
            Self::Outside => "outside",
            Self::Undecided => "undecided",
        }
    }
}

/// The equivalence class a structure was discovered as, asked about orientations. The
/// implementation belongs to the graph layer (a Markov-equivalence membership test); this layer
/// only asks.
pub trait DiscoveredClass {
    /// Whether the class has a member with every `(from, to)` orientation held together.
    fn admits(&self, orientations: &[(String, String)]) -> ClassVerdict;
}

/// The live mechanism of one variable: its version and its declaration.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LiveMechanism {
    /// The live version.
    pub version: MechanismVersionId,
    /// Its declaration.
    pub declaration: MechanismDeclaration,
}

/// What a discovery changes about the structure.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[non_exhaustive]
pub enum ProposalKind {
    /// A parent the live mechanism lacks.
    AddedParent,
    /// A live parent the structure lacks.
    RemovedParent,
    /// A live edge the structure orients the other way.
    ReversedOrientation,
    /// A shared latent cause of two variables.
    LatentCause,
}

impl ProposalKind {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AddedParent => "added_parent",
            Self::RemovedParent => "removed_parent",
            Self::ReversedOrientation => "reversed_orientation",
            Self::LatentCause => "latent_cause",
        }
    }

    const fn tag(self) -> u64 {
        match self {
            Self::AddedParent => 1,
            Self::RemovedParent => 2,
            Self::ReversedOrientation => 3,
            Self::LatentCause => 4,
        }
    }
}

/// The coordinates of a revised mechanism: no number, artifact or evidence identity.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ProposedMechanism {
    /// The output quantity.
    pub output: ScientificQuantity,
    /// The parent quantities, in canonical (variable) order.
    pub parents: Vec<ScientificQuantity>,
    /// The conditioning variables, equal to the parents.
    pub conditioning_variable_ids: Vec<String>,
    /// The shared latent causes.
    pub latent_causes: Vec<LatentCauseDeclaration>,
}

/// The shared latent causes as a set of (latent, set of peers).
fn latent_set(latents: &[LatentCauseDeclaration]) -> Vec<(String, Vec<String>)> {
    canonical_order::set(
        latents
            .iter()
            .map(|l| {
                (l.latent_id.clone(), canonical_order::set(l.shared_with_variable_ids.clone()))
            })
            .collect(),
    )
}

impl ProposedMechanism {
    /// Whether `declaration` has exactly these coordinates (parents, conditioning and shared
    /// causes as sets; the display label of a quantity is not compared).
    #[must_use]
    pub fn matches(&self, declaration: &MechanismDeclaration) -> bool {
        let identities = |quantities: &[ScientificQuantity]| -> Vec<String> {
            canonical_order::set(
                quantities.iter().map(ScientificQuantity::canonical_identity).collect(),
            )
        };
        let conditioning = |ids: &[String]| -> Vec<String> { canonical_order::set(ids.to_vec()) };
        self.output.canonical_identity() == declaration.output.canonical_identity()
            && identities(&self.parents) == identities(&declaration.parents)
            && conditioning(&self.conditioning_variable_ids)
                == conditioning(&declaration.conditioning_variable_ids)
            && latent_set(&self.latent_causes) == latent_set(&declaration.latent_causes)
    }

    fn declaration_like(&self, base: &MechanismDeclaration) -> MechanismDeclaration {
        MechanismDeclaration {
            output: self.output.clone(),
            parents: self.parents.clone(),
            conditioning_variable_ids: self.conditioning_variable_ids.clone(),
            origin: base.origin,
            artifact_id: base.artifact_id.clone(),
            evidence_id: base.evidence_id.clone(),
            latent_causes: self.latent_causes.clone(),
        }
    }

    fn write(&self, writer: &mut CanonicalWriter) {
        writer.text(&self.output.canonical_identity());
        let parents: Vec<String> =
            self.parents.iter().map(ScientificQuantity::canonical_identity).collect();
        writer.text_set(&parents);
        writer.text_set(&self.conditioning_variable_ids);
        writer.sorted_set(latent_set(&self.latent_causes), |writer, (latent, peers)| {
            writer.text(latent).text_set(peers);
        });
    }
}

/// One mechanism a proposal revises: the live version it departs from and the coordinates it
/// proposes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ProposedChange {
    /// The variable.
    pub variable_id: String,
    /// The live version the proposal departs from.
    pub from: MechanismVersionId,
    /// The proposed coordinates.
    pub proposed: ProposedMechanism,
    /// How the revision classifies; never a statistical realization.
    pub classification: RevisionClassification,
    /// What must be re-identified, sorted and distinct.
    pub obligations: Vec<IdentificationObligation>,
}

/// Content identity of a proposal.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct RevisionProposalId(SemanticDigest);

impl RevisionProposalId {
    /// The underlying digest.
    #[must_use]
    pub const fn digest(&self) -> SemanticDigest {
        self.0
    }

    /// Lowercase hex spelling (64 characters).
    #[must_use]
    pub fn to_hex(&self) -> String {
        self.0.to_hex()
    }
}

impl std::fmt::Display for RevisionProposalId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0.to_hex())
    }
}

/// A candidate revision of the live mechanisms, with no standing.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RevisionProposal {
    id: RevisionProposalId,
    kind: ProposalKind,
    changes: Vec<ProposedChange>,
    context: Option<RevisionContext>,
    sources: Vec<SourceId>,
    prior_discovery_passes: u32,
    equivalent: Vec<RevisionProposalId>,
    class_verdict: Option<ClassVerdict>,
}

impl RevisionProposal {
    /// Content identity: kind, every changed mechanism's coordinates and departure version,
    /// the context and the sources. Independent of variable, edge and source order.
    #[must_use]
    pub const fn id(&self) -> RevisionProposalId {
        self.id
    }

    /// What the discovery changes.
    #[must_use]
    pub const fn kind(&self) -> ProposalKind {
        self.kind
    }

    /// The revised mechanisms, in variable order.
    #[must_use]
    pub fn changes(&self) -> &[ProposedChange] {
        &self.changes
    }

    /// The context to specialize to, when the discovery ran in another population; `None`
    /// when the proposal is an alternative in the live context.
    #[must_use]
    pub const fn context(&self) -> Option<&RevisionContext> {
        self.context.as_ref()
    }

    /// The ledger sources of the discovery, sorted and distinct.
    #[must_use]
    pub fn sources(&self) -> &[SourceId] {
        &self.sources
    }

    /// Discovery passes over these observations before this one, as declared by the caller
    /// and counted by the session. A proposal with a prior pass carries no interval claim.
    #[must_use]
    pub const fn prior_discovery_passes(&self) -> u32 {
        self.prior_discovery_passes
    }

    /// Whether the orientation this proposal gives an edge keeps the discovered equivalence
    /// class: `None` when the proposal orients no edge undirected in the class or the class was
    /// not asked ([`propose_revisions`]); otherwise the verdict of the class when the live
    /// orientations of the other undirected edges are kept. [`ClassVerdict::Outside`] means the
    /// proposal departs from the class; [`ClassVerdict::Undecided`] that the class was not a
    /// graph the membership could be decided on.
    #[must_use]
    pub const fn class_verdict(&self) -> Option<ClassVerdict> {
        self.class_verdict
    }

    /// The other proposals that orient the same undirected edge and are members of the class
    /// together with the live orientations of the other undirected edges. Empty when the
    /// proposal is not one of them, and empty for every proposal when the class was asked and
    /// did not admit the orientation.
    #[must_use]
    pub fn equivalent(&self) -> &[RevisionProposalId] {
        &self.equivalent
    }

    /// Every obligation of every change, sorted and distinct.
    #[must_use]
    pub fn obligations(&self) -> Vec<IdentificationObligation> {
        let all: BTreeSet<IdentificationObligation> =
            self.changes.iter().flat_map(|c| c.obligations.iter().cloned()).collect();
        all.into_iter().collect()
    }
}

/// What a structure proposes, and what it leaves unsettled.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ProposalReport {
    proposals: Vec<RevisionProposal>,
    unchanged: Vec<String>,
    not_searched: Vec<String>,
    unresolved: Vec<UnresolvedRevisionIssue>,
    identity: SemanticDigest,
}

impl ProposalReport {
    /// The proposals, in a canonical order.
    #[must_use]
    pub fn proposals(&self) -> &[RevisionProposal] {
        &self.proposals
    }

    /// Searched variables whose live parents the structure confirms.
    #[must_use]
    pub fn unchanged(&self) -> &[String] {
        &self.unchanged
    }

    /// Live variables the search did not cover; nothing is said about their edges.
    #[must_use]
    pub fn not_searched(&self) -> &[String] {
        &self.not_searched
    }

    /// What the structure leaves unsettled: confounding and unresolved edges. None is dropped.
    #[must_use]
    pub fn unresolved(&self) -> &[UnresolvedRevisionIssue] {
        &self.unresolved
    }

    /// Identity of the report, independent of variable, edge and source order.
    #[must_use]
    pub const fn identity(&self) -> SemanticDigest {
        self.identity
    }

    /// One typed refusal per unresolved issue, for a caller that cannot proceed past them.
    #[must_use]
    pub fn refusals(&self) -> Vec<MechanismRevisionRefusal> {
        self.unresolved.iter().map(UnresolvedRevisionIssue::refusal).collect()
    }
}

/// The inputs of [`propose_revisions`].
#[derive(Clone, Copy, Debug)]
pub struct ProposalInput<'a> {
    /// The discovered structure.
    pub structure: &'a DiscoveredStructureView,
    /// The live mechanism of every variable of the target composition.
    pub live: &'a [LiveMechanism],
    /// The ledger sources of the data the discovery read.
    pub sources: &'a [SourceId],
    /// Passes over these observations the caller and the session already count.
    pub prior_discovery_passes: u32,
}

enum Relation {
    Absent,
    Directed { from: String, to: String },
    Undirected,
    Bidirected,
    Unresolved(&'static str),
}

enum Edit {
    AddParent(String),
    RemoveParent(String),
    AddLatent { latent_id: String, other: String },
}

struct Draft {
    kind: ProposalKind,
    edits: BTreeMap<String, Vec<Edit>>,
    /// Drafts sharing a key orient one undirected edge.
    class_key: Option<(String, String)>,
    /// The orientation a draft gives an edge that is undirected in the discovered class.
    orientation: Option<(String, String)>,
}

fn relation_of(edge: &DiscoveredEdge, p: &str) -> Relation {
    if !edge.settled {
        return Relation::Unresolved("search_state_not_definite");
    }
    let (mark_p, mark_q, q) = if edge.a.variable_id == p {
        (edge.a.mark, edge.b.mark, edge.b.variable_id.as_str())
    } else {
        (edge.b.mark, edge.a.mark, edge.a.variable_id.as_str())
    };
    match (mark_p, mark_q) {
        (DiscoveredMark::Conflict, _) | (_, DiscoveredMark::Conflict) => {
            Relation::Unresolved("orientation_conflict")
        }
        (DiscoveredMark::Circle, _) | (_, DiscoveredMark::Circle) => {
            Relation::Unresolved("circle_endpoint")
        }
        (DiscoveredMark::Tail, DiscoveredMark::Arrow) => {
            Relation::Directed { from: p.to_owned(), to: q.to_owned() }
        }
        (DiscoveredMark::Arrow, DiscoveredMark::Tail) => {
            Relation::Directed { from: q.to_owned(), to: p.to_owned() }
        }
        (DiscoveredMark::Tail, DiscoveredMark::Tail) => Relation::Undirected,
        (DiscoveredMark::Arrow, DiscoveredMark::Arrow) => Relation::Bidirected,
    }
}

fn revise(
    live: &BTreeMap<&str, &LiveMechanism>,
    variable: &str,
    edits: &[Edit],
    population: Option<&str>,
) -> ProposedMechanism {
    let base = &live[variable].declaration;
    let mut output = base.output.clone();
    let mut parents: BTreeMap<String, ScientificQuantity> =
        base.parents.iter().map(|p| (p.variable_id.clone(), p.clone())).collect();
    if let Some(population) = population {
        population.clone_into(&mut output.population_id);
        for parent in parents.values_mut() {
            population.clone_into(&mut parent.population_id);
        }
    }
    let mut latents: BTreeMap<String, BTreeSet<String>> = base
        .latent_causes
        .iter()
        .map(|l| (l.latent_id.clone(), l.shared_with_variable_ids.iter().cloned().collect()))
        .collect();
    for edit in edits {
        match edit {
            Edit::AddParent(parent) => {
                let mut quantity = live[parent.as_str()].declaration.output.clone();
                quantity.population_id.clone_from(&output.population_id);
                quantity.regime_id.clone_from(&output.regime_id);
                parents.insert(parent.clone(), quantity);
            }
            Edit::RemoveParent(parent) => {
                parents.remove(parent);
            }
            Edit::AddLatent { latent_id, other } => {
                latents.entry(latent_id.clone()).or_default().insert(other.clone());
            }
        }
    }
    let conditioning_variable_ids: Vec<String> = parents.keys().cloned().collect();
    ProposedMechanism {
        output,
        parents: parents.into_values().collect(),
        conditioning_variable_ids,
        latent_causes: latents
            .into_iter()
            .map(|(latent_id, peers)| LatentCauseDeclaration {
                latent_id,
                shared_with_variable_ids: peers.into_iter().collect(),
            })
            .collect(),
    }
}

fn proposal_digest(
    kind: ProposalKind,
    changes: &[ProposedChange],
    context: Option<&RevisionContext>,
    sources: &[SourceId],
) -> SemanticDigest {
    let mut writer = CanonicalWriter::new(PROPOSAL_TAG);
    writer.word(MECHANISM_REVISION_VERSION).word(kind.tag()).word(changes.len() as u64);
    for change in changes {
        writer.text(&change.variable_id).bytes(change.from.as_bytes());
        change.proposed.write(&mut writer);
    }
    match context {
        Some(context) => {
            writer.presence(true).text(&context.population_id).text(&context.regime_id);
        }
        None => {
            writer.presence(false);
        }
    }
    writer.digest_set(sources.iter().map(|s| *s.digest().as_bytes()).collect());
    SemanticDigest::from_bytes(writer.finish())
}

fn unsettled<'a>(
    unresolved: &mut BTreeSet<UnresolvedRevisionIssue>,
    touched: &mut BTreeSet<&'a str>,
    pair: [&'a str; 2],
    reason: &str,
) {
    unresolved.insert(issue(pair, reason));
    touched.extend(pair);
}

fn issue(variables: [&str; 2], reason: &str) -> UnresolvedRevisionIssue {
    UnresolvedRevisionIssue::UnresolvedStructure {
        edges: vec![format!("{}--{}", variables[0], variables[1])],
        reason: reason.to_owned(),
    }
}

fn input_refusals(input: &ProposalInput<'_>, known: &BTreeSet<&str>) -> Refusals {
    let mut refusals = Vec::new();
    let mut seen: BTreeSet<(&'static str, String)> = BTreeSet::new();
    let mut push = |refusal: MechanismRevisionRefusal| {
        if seen.insert((refusal.detail, refusal.subject.clone())) {
            refusals.push(refusal);
        }
    };
    if input.sources.is_empty() {
        push(refuse!(
            "invalid_argument",
            PROPOSAL_SOURCE_UNKNOWN,
            "sources",
            "name the ledger sources of the data the discovery read"
        ));
    }
    for variable in &input.structure.variables {
        if !known.contains(variable.as_str()) {
            push(refuse!(
                "unknown_variable",
                PROPOSAL_UNKNOWN_VARIABLE,
                variable.clone(),
                "search only variables the lineage holds a live mechanism for"
            ));
        }
    }
    for edge in &input.structure.edges {
        for end in [&edge.a, &edge.b] {
            if end.lag > 0 {
                push(refuse!(
                    "route_not_supported",
                    PROPOSAL_UNSUPPORTED_LAG,
                    format!("{}@{}", end.variable_id, end.lag),
                    "propose from a static structure; a composition holds one mechanism per variable at one horizon"
                ));
            } else if !known.contains(end.variable_id.as_str()) {
                push(refuse!(
                    "unknown_variable",
                    PROPOSAL_UNKNOWN_VARIABLE,
                    end.variable_id.clone(),
                    "search only variables the lineage holds a live mechanism for"
                ));
            }
        }
    }
    refusals
}

/// Propose revisions of the live mechanisms from a discovered structure.
///
/// For every pair of searched live variables the live relation (a parent edge, or none) is
/// compared with the discovered one; see the module documentation for the cases. Each
/// proposal departs from the live version of every mechanism it changes, carries only
/// coordinates and the obligations that follow from them, and is identified by a digest that
/// does not depend on the order of variables, edges or sources. Nothing is accepted and no
/// version is created.
///
/// # Errors
/// A structure with a lagged node, one that names a variable the lineage holds no live
/// mechanism for, and a call without sources.
pub fn propose_revisions(input: &ProposalInput<'_>) -> Result<ProposalReport, Refusals> {
    propose(input, None)
}

/// [`propose_revisions`], with the orientations of edges undirected in the discovered class
/// judged by the class itself.
///
/// A proposal that orients such an edge carries the class's verdict on its orientation together
/// with the live orientations of the other undirected edges ([`RevisionProposal::class_verdict`]).
/// Only orientations the class admits are marked as equivalent members; an orientation that
/// would create an unshielded collider the class does not carry is reported as outside it.
///
/// # Errors
/// As [`propose_revisions`].
pub fn propose_revisions_in_class(
    input: &ProposalInput<'_>,
    class: &dyn DiscoveredClass,
) -> Result<ProposalReport, Refusals> {
    propose(input, Some(class))
}

#[allow(clippy::too_many_lines)]
fn propose(
    input: &ProposalInput<'_>,
    class: Option<&dyn DiscoveredClass>,
) -> Result<ProposalReport, Refusals> {
    let live: BTreeMap<&str, &LiveMechanism> =
        input.live.iter().map(|l| (l.declaration.output.variable_id.as_str(), l)).collect();
    let known: BTreeSet<&str> = live.keys().copied().collect();
    let refusals = input_refusals(input, &known);
    if !refusals.is_empty() {
        return Err(refusals);
    }
    let structure = input.structure;
    let population = structure.population_id.as_deref();
    let searched: BTreeSet<&str> = structure
        .variables
        .iter()
        .map(String::as_str)
        .chain(
            structure
                .edges
                .iter()
                .flat_map(|e| [e.a.variable_id.as_str(), e.b.variable_id.as_str()]),
        )
        .collect();
    let not_searched: Vec<String> =
        known.iter().filter(|v| !searched.contains(**v)).map(|v| (*v).to_owned()).collect();
    let parents_of: BTreeMap<&str, BTreeSet<&str>> = live
        .iter()
        .map(|(variable, mechanism)| {
            (
                *variable,
                mechanism.declaration.parents.iter().map(|p| p.variable_id.as_str()).collect(),
            )
        })
        .collect();

    let mut unresolved: BTreeSet<UnresolvedRevisionIssue> = BTreeSet::new();
    let mut by_pair: BTreeMap<(&str, &str), Vec<&DiscoveredEdge>> = BTreeMap::new();
    for edge in &structure.edges {
        let (a, b) = (edge.a.variable_id.as_str(), edge.b.variable_id.as_str());
        if a == b {
            unresolved.insert(issue([a, a], "self_edge"));
        } else {
            by_pair.entry(if a < b { (a, b) } else { (b, a) }).or_default().push(edge);
        }
    }

    let mut touched: BTreeSet<&str> = BTreeSet::new();
    let mut drafts: Vec<Draft> = Vec::new();
    let variables: Vec<&str> = searched.iter().copied().filter(|v| known.contains(v)).collect();
    // Only a pair with a discovered edge or a live edge can differ; every other pair is absent
    // on both sides, so the work is linear in the edges.
    let mut pairs: BTreeSet<(&str, &str)> = by_pair.keys().copied().collect();
    for (child, parents) in &parents_of {
        for parent in parents {
            if searched.contains(child) && searched.contains(parent) {
                pairs.insert(if parent < child { (*parent, *child) } else { (*child, *parent) });
            }
        }
    }
    for &(p, q) in &pairs {
        let relation = match by_pair.get(&(p, q)).map(Vec::as_slice) {
            None | Some([]) => Relation::Absent,
            Some([edge]) => relation_of(edge, p),
            Some(_) => Relation::Unresolved("duplicate_edge"),
        };
        let p_to_q = parents_of[q].contains(p);
        let q_to_p = parents_of[p].contains(q);
        if p_to_q && q_to_p {
            unresolved.insert(issue([p, q], "live_mechanisms_are_cyclic"));
            touched.extend([p, q]);
            continue;
        }
        let live_edge: Option<(&str, &str)> = if p_to_q {
            Some((p, q))
        } else if q_to_p {
            Some((q, p))
        } else {
            None
        };
        let latent_id = format!("latent:{p}|{q}");
        match (live_edge, relation) {
            (_, Relation::Unresolved(reason)) => {
                unsettled(&mut unresolved, &mut touched, [p, q], reason);
            }
            (None, Relation::Absent) => {}
            (None, Relation::Directed { .. }) if structure.orientation_conflict => {
                unsettled(&mut unresolved, &mut touched, [p, q], "orientation_conflict");
            }
            (None, Relation::Directed { from, to }) => {
                touched.extend([p, q]);
                drafts.push(Draft {
                    kind: ProposalKind::AddedParent,
                    edits: BTreeMap::from([(to, vec![Edit::AddParent(from)])]),
                    class_key: None,
                    orientation: None,
                });
            }
            (None, Relation::Undirected) => {
                touched.extend([p, q]);
                for (from, to) in [(p, q), (q, p)] {
                    drafts.push(Draft {
                        kind: ProposalKind::AddedParent,
                        edits: BTreeMap::from([(
                            to.to_owned(),
                            vec![Edit::AddParent(from.to_owned())],
                        )]),
                        class_key: Some((p.to_owned(), q.to_owned())),
                        orientation: Some((from.to_owned(), to.to_owned())),
                    });
                }
            }
            (None, Relation::Bidirected) => {
                touched.extend([p, q]);
                unresolved.insert(UnresolvedRevisionIssue::Confounding {
                    variable_id: p.to_owned(),
                    detail: format!("a bidirected edge joins {p} and {q}"),
                });
                drafts.push(Draft {
                    kind: ProposalKind::LatentCause,
                    edits: BTreeMap::from([
                        (
                            p.to_owned(),
                            vec![Edit::AddLatent {
                                latent_id: latent_id.clone(),
                                other: q.to_owned(),
                            }],
                        ),
                        (q.to_owned(), vec![Edit::AddLatent { latent_id, other: p.to_owned() }]),
                    ]),
                    class_key: None,
                    orientation: None,
                });
            }
            (Some((from, to)), Relation::Absent) => {
                if structure.search_incomplete {
                    unsettled(&mut unresolved, &mut touched, [p, q], "search_incomplete");
                } else {
                    touched.extend([p, q]);
                    drafts.push(Draft {
                        kind: ProposalKind::RemovedParent,
                        edits: BTreeMap::from([(
                            to.to_owned(),
                            vec![Edit::RemoveParent(from.to_owned())],
                        )]),
                        class_key: None,
                        orientation: None,
                    });
                }
            }
            (Some((from, to)), Relation::Directed { from: f, .. }) => {
                if f == from {
                    // The structure confirms the live edge.
                } else if structure.orientation_conflict {
                    unsettled(&mut unresolved, &mut touched, [p, q], "orientation_conflict");
                } else {
                    touched.extend([p, q]);
                    drafts.push(reversal(from, to));
                }
            }
            (Some((from, to)), Relation::Undirected) => {
                if structure.orientation_conflict {
                    unsettled(&mut unresolved, &mut touched, [p, q], "orientation_conflict");
                } else {
                    touched.extend([p, q]);
                    let mut draft = reversal(from, to);
                    draft.class_key = Some((p.to_owned(), q.to_owned()));
                    draft.orientation = Some((to.to_owned(), from.to_owned()));
                    drafts.push(draft);
                }
            }
            (Some((from, to)), Relation::Bidirected) => {
                touched.extend([p, q]);
                unresolved.insert(UnresolvedRevisionIssue::Confounding {
                    variable_id: p.to_owned(),
                    detail: format!("a bidirected edge joins {p} and {q}"),
                });
                drafts.push(Draft {
                    kind: ProposalKind::LatentCause,
                    edits: BTreeMap::from([
                        (
                            to.to_owned(),
                            vec![
                                Edit::RemoveParent(from.to_owned()),
                                Edit::AddLatent {
                                    latent_id: latent_id.clone(),
                                    other: from.to_owned(),
                                },
                            ],
                        ),
                        (
                            from.to_owned(),
                            vec![Edit::AddLatent { latent_id, other: to.to_owned() }],
                        ),
                    ]),
                    class_key: None,
                    orientation: None,
                });
            }
        }
    }

    let sources: Vec<SourceId> = canonical_order::set(input.sources.to_vec());
    // The live orientation of every edge the discovery leaves undirected, by pair.
    let mut live_undirected: Vec<((String, String), (String, String))> = Vec::new();
    for (&(p, q), edges) in &by_pair {
        let [edge] = edges.as_slice() else { continue };
        if !matches!(relation_of(edge, p), Relation::Undirected) {
            continue;
        }
        let orientation = match (parents_of[q].contains(p), parents_of[p].contains(q)) {
            (true, false) => (p.to_owned(), q.to_owned()),
            (false, true) => (q.to_owned(), p.to_owned()),
            _ => continue,
        };
        live_undirected.push(((p.to_owned(), q.to_owned()), orientation));
    }
    let mut built: Vec<(RevisionProposal, Option<(String, String)>)> = Vec::new();
    for draft in drafts {
        let mut changes = Vec::with_capacity(draft.edits.len());
        for (variable, edits) in &draft.edits {
            let base = live[variable.as_str()];
            let proposed = revise(&live, variable, edits, population);
            let revised = proposed.declaration_like(&base.declaration);
            let classification = classify_revision(&base.declaration, &revised);
            let obligations = declaration_obligations(variable, &base.declaration, &revised);
            changes.push(ProposedChange {
                variable_id: variable.clone(),
                from: base.version,
                proposed,
                classification,
                obligations,
            });
        }
        let context = changes.first().and_then(|c| {
            let base = &live[c.variable_id.as_str()].declaration.output;
            (c.proposed.output.population_id != base.population_id)
                .then(|| RevisionContext::of(&c.proposed.output))
        });
        let id =
            RevisionProposalId(proposal_digest(draft.kind, &changes, context.as_ref(), &sources));
        let class_verdict = match (class, &draft.orientation, &draft.class_key) {
            (Some(class), Some(own), Some(pair)) => {
                let baseline: Vec<(String, String)> = live_undirected
                    .iter()
                    .filter(|(other, _)| other != pair)
                    .map(|(_, orientation)| orientation.clone())
                    .collect();
                // The live orientations bind only when the class admits them by themselves; an
                // off-class live graph does not make an unrelated proposal depart from the class.
                let mut held =
                    if baseline.is_empty() || class.admits(&baseline) == ClassVerdict::Member {
                        baseline
                    } else {
                        Vec::new()
                    };
                held.push(own.clone());
                Some(class.admits(&held))
            }
            _ => None,
        };
        built.push((
            RevisionProposal {
                id,
                kind: draft.kind,
                changes,
                context,
                sources: sources.clone(),
                prior_discovery_passes: input.prior_discovery_passes,
                equivalent: Vec::new(),
                class_verdict,
            },
            draft.class_key,
        ));
    }
    // Ordered by kind, changed variables and id; the id is a digest of the proposal, so two
    // proposals with one id are one proposal and the position never decides an order.
    let keyed: Vec<_> = built
        .iter()
        .enumerate()
        .map(|(position, (p, _))| {
            (
                p.kind,
                p.changes.iter().map(|c| c.variable_id.clone()).collect::<Vec<_>>(),
                p.id,
                position,
            )
        })
        .collect();
    let mut slots: Vec<Option<_>> = built.into_iter().map(Some).collect();
    let mut built: Vec<_> = canonical_order::multiset(keyed)
        .into_iter()
        .filter_map(|(_, _, _, position)| slots[position].take())
        .collect();
    built.dedup_by(|(a, _), (b, _)| a.id == b.id);
    let groups: BTreeMap<(String, String), Vec<RevisionProposalId>> =
        built.iter().fold(BTreeMap::new(), |mut acc, (proposal, key)| {
            if let Some(key) = key
                && proposal.class_verdict.is_none_or(|v| v == ClassVerdict::Member)
            {
                acc.entry(key.clone()).or_default().push(proposal.id);
            }
            acc
        });
    let proposals: Vec<RevisionProposal> = built
        .into_iter()
        .map(|(mut proposal, key)| {
            let member = proposal.class_verdict.is_none_or(|v| v == ClassVerdict::Member);
            if let Some(members) = key.filter(|_| member).and_then(|k| groups.get(&k)) {
                proposal.equivalent =
                    members.iter().copied().filter(|id| *id != proposal.id).collect();
            }
            proposal
        })
        .collect();

    let unchanged: Vec<String> =
        variables.iter().filter(|v| !touched.contains(**v)).map(|v| (*v).to_owned()).collect();
    let unresolved: Vec<UnresolvedRevisionIssue> = unresolved.into_iter().collect();
    let identity = report_identity(&proposals, &unchanged, &not_searched, &unresolved);
    Ok(ProposalReport { proposals, unchanged, not_searched, unresolved, identity })
}

fn reversal(from: &str, to: &str) -> Draft {
    Draft {
        kind: ProposalKind::ReversedOrientation,
        edits: BTreeMap::from([
            (to.to_owned(), vec![Edit::RemoveParent(from.to_owned())]),
            (from.to_owned(), vec![Edit::AddParent(to.to_owned())]),
        ]),
        class_key: None,
        orientation: None,
    }
}

fn report_identity(
    proposals: &[RevisionProposal],
    unchanged: &[String],
    not_searched: &[String],
    unresolved: &[UnresolvedRevisionIssue],
) -> SemanticDigest {
    let mut writer = CanonicalWriter::new(REPORT_TAG);
    writer.word(MECHANISM_REVISION_VERSION);
    writer.digest_set(proposals.iter().map(|p| *p.id.digest().as_bytes()).collect());
    writer.texts(unchanged).texts(not_searched).word(unresolved.len() as u64);
    for item in unresolved {
        writer.text(item.as_str());
        match item {
            UnresolvedRevisionIssue::UnresolvedStructure { edges, reason } => {
                writer.texts(edges).text(reason);
            }
            UnresolvedRevisionIssue::Confounding { variable_id, detail } => {
                writer.text(variable_id).text(detail);
            }
            _ => {}
        }
    }
    SemanticDigest::from_bytes(writer.finish())
}

#[cfg(test)]
mod identity_collection_review {
    use super::*;
    use crate::identity_laws::assert_injective;
    use crate::mechanism_composition::{MECHANISM_VALUE_FUNCTIONAL, MechanismOriginKind};
    use crate::quantity::QuantityRole;

    fn quantity(id: &str) -> ScientificQuantity {
        ScientificQuantity {
            variable_id: id.into(),
            variable_name: id.into(),
            role: QuantityRole::Outcome,
            units: "unit".into(),
            population_id: "pop".into(),
            regime_id: "obs".into(),
            horizon: 0,
            functional_id: MECHANISM_VALUE_FUNCTIONAL.into(),
            conditioning: vec![],
            transform_id: "identity".into(),
        }
    }
    fn proposed(id: &str) -> ProposedMechanism {
        ProposedMechanism {
            output: quantity(id),
            parents: vec![],
            conditioning_variable_ids: vec![],
            latent_causes: vec![],
        }
    }
    fn change(id: &str, version: u8) -> ProposedChange {
        let proposed = proposed(id);
        let decl = MechanismDeclaration {
            output: proposed.output.clone(),
            parents: vec![],
            conditioning_variable_ids: vec![],
            origin: MechanismOriginKind::Fitted,
            artifact_id: "fit".into(),
            evidence_id: "evidence".into(),
            latent_causes: vec![],
        };
        ProposedChange {
            variable_id: id.into(),
            from: MechanismVersionId::from_digest(SemanticDigest::from_bytes([version; 32])),
            classification: classify_revision(&decl, &decl),
            proposed,
            obligations: vec![],
        }
    }
    #[test]
    fn site_proposed_mechanism_set_roles() {
        let mut cases = Vec::new();
        for p in 0..4 {
            for c in 0..4 {
                for l in 0..2 {
                    for reverse in [false, true] {
                        let mut value = proposed("y");
                        value.parents = (0..2)
                            .filter(|i| p & (1 << i) != 0)
                            .map(|i| quantity(if i == 0 { "a" } else { "b" }))
                            .collect();
                        value.conditioning_variable_ids = (0..2)
                            .filter(|i| c & (1 << i) != 0)
                            .map(|i| if i == 0 { "a".into() } else { "b".into() })
                            .collect();
                        if l == 1 {
                            value.latent_causes.push(LatentCauseDeclaration {
                                latent_id: "u".into(),
                                shared_with_variable_ids: vec!["a".into(), "b".into()],
                            });
                        }
                        if reverse {
                            value.parents.reverse();
                            value.conditioning_variable_ids.reverse();
                            if let Some(latent) = value.latent_causes.first_mut() {
                                latent.shared_with_variable_ids.reverse();
                                latent.shared_with_variable_ids.push("a".into());
                            }
                        }
                        cases.push(((p, c, l), value));
                    }
                }
            }
        }
        assert_injective(
            &cases,
            |(key, _)| *key,
            |(_, value)| {
                let mut w = CanonicalWriter::new("proposal-test");
                value.write(&mut w);
                Some(w.finish())
            },
        );
    }
    #[test]
    fn site_proposal_digest_change_order_and_context() {
        let mut cases = Vec::new();
        for order in 0..2 {
            for kind in 0..2 {
                for context in 0..2 {
                    let mut changes = vec![change("a", 1), change("b", 2)];
                    if order == 1 {
                        changes.reverse();
                    }
                    let kind_value = if kind == 0 {
                        ProposalKind::AddedParent
                    } else {
                        ProposalKind::RemovedParent
                    };
                    let ctx = (context == 1).then(|| RevisionContext {
                        population_id: "pop".into(),
                        regime_id: "regime".into(),
                    });
                    cases.push((
                        (order, kind, context),
                        proposal_digest(kind_value, &changes, ctx.as_ref(), &[]),
                    ));
                }
            }
        }
        assert_injective(&cases, |(key, _)| *key, |(_, digest)| Some(*digest));
    }
    #[test]
    fn site_report_identity_proposal_set_and_ordered_roles() {
        let proposal = |n| RevisionProposal {
            id: RevisionProposalId(SemanticDigest::from_bytes([n; 32])),
            kind: ProposalKind::AddedParent,
            changes: vec![],
            context: None,
            sources: vec![],
            prior_discovery_passes: 0,
            equivalent: vec![],
            class_verdict: None,
        };
        let mut cases = Vec::new();
        for mask in 0..4 {
            for role in 0..4 {
                for reverse in [false, true] {
                    let mut proposals: Vec<_> = (0..2)
                        .filter(|i| mask & (1 << i) != 0)
                        .map(|i| proposal(u8::try_from(i).expect("index is below two") + 1))
                        .collect();
                    if reverse {
                        proposals.reverse();
                        if let Some(p) = proposals.first().cloned() {
                            proposals.push(p);
                        }
                    }
                    let unchanged = if role & 1 != 0 { vec!["x".into()] } else { vec![] };
                    let not_searched = if role & 2 != 0 { vec!["x".into()] } else { vec![] };
                    cases.push((
                        (mask, role),
                        report_identity(&proposals, &unchanged, &not_searched, &[]),
                    ));
                }
            }
        }
        assert_injective(&cases, |(key, _)| *key, |(_, digest)| Some(*digest));
        assert_ne!(
            report_identity(&[], &["a".into(), "b".into()], &[], &[]),
            report_identity(&[], &["b".into(), "a".into()], &[], &[])
        );
    }
}
