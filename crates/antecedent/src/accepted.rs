//! `AcceptedGraph`: a graph a caller has reviewed and accepted, recorded in its type.
//!
//! Identification is evaluated before estimation, and a partial graph is never silently
//! completed. Use this module when a structure comes from discovery, a file or another tool:
//! accepting it here moves the review decision to the point where the graph enters the
//! library, instead of to a late check inside `compile()`.
//!
//! [`AcceptedGraph`] records acceptance in the type system. Class-aware
//! identification still validates that the accepted marks support estimation. PAG circles and CPDAG
//! undirected edges are class information a class-aware identifier consumes;
//! they may remain on an accepted graph. Conflict and bidirected marks that
//! cannot complete are refused before estimation.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::{CausalSchema, NodeRef, TemporalNodeKey, VariableId};
use antecedent_graph::{
    Admg, Cpdag, CpdagReview, Dag, DagReview, DenseNodeId, Endpoint, Pag, PagReview, TemporalAdmg,
    TemporalCpdag, TemporalCpdagReview, TemporalDag, TemporalGraphReview, TemporalPag,
    TemporalPagReview,
};

use crate::error::{CausalError, PendingEdge, ReviewKind};

/// Human-readable identifier for a static [`VariableId`]-addressed node (`"V3"`).
fn variable_name(id: VariableId) -> String {
    id.to_string()
}

/// Identifier for a temporal node key: `"V3@-1"`, or `"V3@0"` for contemporaneous.
fn temporal_key_name(key: TemporalNodeKey) -> String {
    format!("{}@{}", key.variable, key.offset)
}

/// Identifier for a [`NodeRef`], matching [`temporal_key_name`]'s `variable@offset`
/// scheme (used where only the pre-dense-indexing node identity is available, e.g.
/// [`TemporalPag`]'s node table).
fn node_ref_name(node: NodeRef) -> String {
    match node {
        NodeRef::Static(v) | NodeRef::Context { variable: v, .. } => variable_name(v),
        NodeRef::Lagged { variable, lag } if lag.raw() == 0 => format!("{variable}@0"),
        NodeRef::Lagged { variable, lag } => format!("{variable}@-{}", lag.raw()),
        NodeRef::Unfolded { variable, offset } => format!("{variable}@{offset}"),
    }
}

/// Wire string for an [`Endpoint`] mark: `"tail"`, `"arrow"`, `"circle"`, or
/// `"conflict"` — the same vocabulary the Python `GraphEdge` binding uses.
const fn endpoint_str(mark: Endpoint) -> &'static str {
    match mark {
        Endpoint::Tail => "tail",
        Endpoint::Arrow => "arrow",
        Endpoint::Circle => "circle",
        Endpoint::Conflict => "conflict",
    }
}

/// [`PendingEdge`]s for `(from, to)` pairs that are always tail-at-source,
/// arrow-at-target: accepted-DAG-edge and directed-CPDAG-edge pending lists only ever
/// hold Tail-Arrow pairs (see `MarkedEdge::parent_child`), so the marks need no graph
/// lookup.
fn pending_directed(edges: &[(VariableId, VariableId)]) -> Vec<PendingEdge> {
    edges
        .iter()
        .map(|&(from, to)| {
            PendingEdge::new(variable_name(from), variable_name(to), "tail", "arrow")
        })
        .collect()
}

/// Temporal counterpart of [`pending_directed`].
fn pending_directed_temporal(edges: &[(TemporalNodeKey, TemporalNodeKey)]) -> Vec<PendingEdge> {
    edges
        .iter()
        .map(|&(from, to)| {
            PendingEdge::new(temporal_key_name(from), temporal_key_name(to), "tail", "arrow")
        })
        .collect()
}

/// [`PendingEdge`]s for circle-bearing static PAG edges, resolving each pair's real
/// marks from the graph rather than assuming both ends are circles (one side can be a
/// definite tail or arrow with only the other circled).
fn pending_pag_circles(graph: &Pag, circles: &[(DenseNodeId, DenseNodeId)]) -> Vec<PendingEdge> {
    circles
        .iter()
        .filter_map(|&(a, b)| {
            // Pag nodes are positional: DenseNodeId(i) is VariableId(i) (see
            // AcceptedGraph's own doc comment on this invariant).
            graph.edge_between(a, b).map(|edge| {
                PendingEdge::new(
                    variable_name(VariableId::from_raw(a.raw())),
                    variable_name(VariableId::from_raw(b.raw())),
                    endpoint_str(edge.at_a),
                    endpoint_str(edge.at_b),
                )
            })
        })
        .collect()
}

/// Temporal counterpart of [`pending_pag_circles`]. Unlike the static case,
/// [`TemporalPag`] dense ids are not positional variable ids, so each endpoint's
/// [`NodeRef`] is read from the graph's node table.
fn pending_temporal_pag_circles(
    graph: &TemporalPag,
    circles: &[(DenseNodeId, DenseNodeId)],
) -> Vec<PendingEdge> {
    circles
        .iter()
        .filter_map(|&(a, b)| {
            let edge = graph.edge_between(a, b)?;
            let source = *graph.nodes().get(a.as_usize())?;
            let target = *graph.nodes().get(b.as_usize())?;
            Some(PendingEdge::new(
                node_ref_name(source),
                node_ref_name(target),
                endpoint_str(edge.at_a),
                endpoint_str(edge.at_b),
            ))
        })
        .collect()
}

/// [`PendingEdge`]s for a raw (directly asserted) [`Cpdag`]'s undirected and conflict
/// marks — used by [`AcceptedGraph::cpdag`], which asserts a graph directly rather
/// than completing a review artifact, so there is no stored pending list to draw from.
fn pending_cpdag_marks(graph: &Cpdag) -> Vec<PendingEdge> {
    graph
        .edges()
        .into_iter()
        .filter(|e| e.is_undirected() || e.is_conflict())
        .map(|e| {
            let source =
                graph.variable_id(e.a).map_or_else(|| format!("N{}", e.a.raw()), variable_name);
            let target =
                graph.variable_id(e.b).map_or_else(|| format!("N{}", e.b.raw()), variable_name);
            PendingEdge::new(source, target, endpoint_str(e.at_a), endpoint_str(e.at_b))
        })
        .collect()
}

/// Temporal counterpart of [`pending_cpdag_marks`].
fn pending_temporal_cpdag_marks(graph: &TemporalCpdag) -> Vec<PendingEdge> {
    graph
        .edges()
        .into_iter()
        .filter(|e| e.is_undirected() || e.is_conflict())
        .map(|e| {
            let source = graph
                .temporal_key(e.a)
                .map_or_else(|| format!("N{}", e.a.raw()), temporal_key_name);
            let target = graph
                .temporal_key(e.b)
                .map_or_else(|| format!("N{}", e.b.raw()), temporal_key_name);
            PendingEdge::new(source, target, endpoint_str(e.at_a), endpoint_str(e.at_b))
        })
        .collect()
}

/// Which graph class an [`AcceptedGraph`] holds.
///
/// Graph classes stay distinct — they are not interchangeable aliases. A [`Cpdag`]
/// that happens to be fully oriented is still class [`Self::Cpdag`], not silently
/// reinterpreted as [`Self::Dag`]; downstream code that cares about the difference
/// (e.g. identification dispatch) can still tell them apart.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum GraphClass {
    /// Fully directed acyclic graph.
    Dag,
    /// Acyclic directed mixed graph (directed + bidirected edges).
    Admg,
    /// Completed partial DAG (all marks directed).
    Cpdag,
    /// Partial ancestral graph (circle marks allowed).
    Pag,
    /// Fully directed temporal DAG.
    TemporalDag,
    /// Completed temporal CPDAG (all marks directed).
    TemporalCpdag,
    /// Temporal partial ancestral graph (circle marks allowed).
    TemporalPag,
    /// Lagged ADMG: directed edges plus bidirected latent confounding.
    TemporalAdmg,
    /// Schema-bound randomized trial contract; carries no causal graph.
    RandomizedTrial,
}

impl GraphClass {
    /// Wire name used by the support matrix (`assurance/support/generated/support_axes.toml`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dag => "Dag",
            Self::Admg => "Admg",
            Self::Cpdag => "Cpdag",
            Self::Pag => "Pag",
            Self::TemporalDag => "TemporalDag",
            Self::TemporalCpdag => "TemporalCpdag",
            Self::TemporalPag => "TemporalPag",
            Self::TemporalAdmg => "TemporalAdmg",
            Self::RandomizedTrial => "RandomizedTrial",
        }
    }

    /// Incomplete temporal class: completions remain explicit, never a supplied DAG.
    #[must_use]
    pub const fn is_incomplete_temporal(self) -> bool {
        matches!(self, Self::TemporalCpdag | Self::TemporalPag)
    }
}

/// Borrowed, class-tagged view of the graph inside an [`AcceptedGraph`].
///
/// The variant is the class: [`Self::class`] is derived from it, so a match arm
/// receives exactly the graph its class names.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum GraphRef<'a> {
    /// Fully directed acyclic graph.
    Dag(&'a Dag),
    /// Acyclic directed mixed graph.
    Admg(&'a Admg),
    /// Completed partial DAG.
    Cpdag(&'a Cpdag),
    /// Partial ancestral graph.
    Pag(&'a Pag),
    /// Fully directed temporal DAG.
    TemporalDag(&'a TemporalDag),
    /// Completed temporal CPDAG.
    TemporalCpdag(&'a TemporalCpdag),
    /// Temporal partial ancestral graph.
    TemporalPag(&'a TemporalPag),
    /// Lagged ADMG.
    TemporalAdmg(&'a TemporalAdmg),
    /// Schema-bound randomized trial contract; carries no causal graph.
    RandomizedTrial,
}

impl GraphRef<'_> {
    /// The static ADMG a mixed-graph route reads: an [`Admg`] as held, or a
    /// temporal ADMG's functional projection. `None` for every other class.
    ///
    /// # Errors
    ///
    /// [`CausalError::Compile`] when the temporal ADMG has no functional projection.
    pub fn projected_admg(&self) -> Result<Option<Admg>, CausalError> {
        match self {
            Self::Admg(graph) => Ok(Some((*graph).clone())),
            Self::TemporalAdmg(graph) => {
                graph.project_preserving_functional().map(Some).map_err(CausalError::rejected)
            }
            _ => Ok(None),
        }
    }

    /// The graph class this view carries.
    #[must_use]
    pub const fn class(&self) -> GraphClass {
        match self {
            Self::Dag(_) => GraphClass::Dag,
            Self::Admg(_) => GraphClass::Admg,
            Self::Cpdag(_) => GraphClass::Cpdag,
            Self::Pag(_) => GraphClass::Pag,
            Self::TemporalDag(_) => GraphClass::TemporalDag,
            Self::TemporalCpdag(_) => GraphClass::TemporalCpdag,
            Self::TemporalPag(_) => GraphClass::TemporalPag,
            Self::TemporalAdmg(_) => GraphClass::TemporalAdmg,
            Self::RandomizedTrial => GraphClass::RandomizedTrial,
        }
    }
}

/// Internal storage: one owned graph per supported class.
///
/// Private — callers only ever observe this through [`AcceptedGraph::graph_ref`], [`AcceptedGraph::class`] and the
/// `as_*` accessors, never by matching on the representation directly.
#[derive(Clone, Debug)]
enum GraphKind {
    Dag(Dag),
    Admg(Admg),
    Cpdag(Cpdag),
    Pag(Pag),
    TemporalDag(TemporalDag),
    TemporalCpdag(TemporalCpdag),
    TemporalPag(TemporalPag),
    TemporalAdmg(TemporalAdmg),
    RandomizedTrial,
}

/// Asserted-or-accepted causal structure.
///
/// Construction is the review gate for marks that *block* estimation.
/// [`Self::dag`], [`Self::admg`], [`Self::pag`], [`Self::temporal_dag`], and
/// [`From<Cpdag>`] are infallible: those classes either cannot be partial, or
/// their remaining marks are information a class-aware identifier consumes
/// (PAG circles, CPDAG undirected edges).
///
/// [`Self::cpdag`] and [`Self::temporal_cpdag`] are fallible only for conflict
/// (`x-x`) marks. [`Self::temporal_pag`] cannot fail: circles are class
/// information. [`Self::accept`] stays fallible for incomplete review artifacts.
#[derive(Clone, Debug)]
pub struct AcceptedGraph {
    kind: GraphKind,
    version: u32,
    algorithm_id: Option<Arc<str>>,
    /// Ordered variable names this structure's node indices refer to, when bound via
    /// [`Self::with_schema`]. `None` when the structure was never bound (the default) —
    /// binding is opt-in so existing callers are unaffected.
    schema_names: Option<Arc<[Arc<str>]>>,
    /// The compiled search and review this structure came from, when it was
    /// accepted from a compiled discovery. `None` for a supplied structure.
    provenance: Option<Arc<StructureProvenance>>,
}

/// Where a discovered structure came from: the compiled search that produced
/// it and the review gate that accepted it.
///
/// A study prepared on the accepted structure carries this record in its
/// contract and binds its digest into the program identity and the lowered
/// program's evidence. Identification excludes it, as it excludes the
/// discovery algorithm: re-accepting the same graph does not change what is
/// identified, but a fit on a graph from another search is another program.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct StructureProvenance {
    /// Search method id (for example `pc`, `pcmci_plus`, `order_mcmc`).
    pub method: Arc<str>,
    /// Inference mode the method declared (`frequentist` or `bayesian`).
    pub inference: Arc<str>,
    /// Structure class the search returned; CPDAG and PAG stay classes.
    pub discovered_class: Arc<str>,
    /// Canonical digest of the discovery query: variables, method, bounds and
    /// the digest of the executable configuration.
    pub query: [u8; 32],
    /// The bounds the search ran under, as a stable label.
    pub search_bounds: Arc<str>,
    /// Identity of the data snapshot the search read.
    pub data_snapshot: [u8; 32],
    /// Identity of the lowered discovery program.
    pub program: [u8; 32],
    /// Claim id of the discovery execution.
    pub claim: [u8; 32],
    /// How the review gate accepted the structure: `accepted` when nothing was
    /// pending, `accepted_after_review` when pending marks were resolved.
    pub review: Arc<str>,
    /// Pending marks the review resolved.
    pub resolved_marks: u64,
    /// The per-edge prior probabilities and soft tiers the posterior is a posterior under, as
    /// the query declared them; `None` when the search declared none.
    pub structure_prior: Option<Arc<str>>,
    /// How the posterior was pooled over the completed tables of an uncertain measurement or
    /// missing data; `None` for a search that ran on one table.
    pub pooling: Option<StructurePooling>,
}

/// The pooling of a structure posterior over imputations: the search ran on every completed
/// table and the per-table posteriors were mixed with equal weight.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct StructurePooling {
    /// The pooling rule (`equal_weight_mixture_of_per_imputation_posteriors`).
    pub method: Arc<str>,
    /// Number of completed tables the search ran on.
    pub imputations: u64,
    /// Identity of what produced the completed tables: the measurement or missing-data
    /// declaration and the data it read, or the digest of the tables themselves.
    pub source: Arc<str>,
}

/// Recorded-assumption id of the structure stage a result consumed.
pub const STRUCTURE_STAGE_ASSUMPTION_ID: &str = "estimate.structure_posterior";

impl StructureProvenance {
    /// Explicit probability score bound by this accepted exact discovery program.
    #[must_use]
    pub fn graph_score(&self) -> Option<&str> {
        self.search_bounds.rsplit_once("; graph_score=").map(|(_, score)| score)
    }

    /// The statement of the stage a result consumed: the search and its declared structure
    /// prior and, when pooled, the pooling over imputations and what produced them.
    #[must_use]
    pub fn statement(&self) -> String {
        use std::fmt::Write as _;
        let mut text = format!(
            "structure posterior: method {} ({} inference, {} class, bounds {}, review {})",
            self.method, self.inference, self.discovered_class, self.search_bounds, self.review
        );
        if let Some(prior) = &self.structure_prior {
            text.push_str("; structure prior ");
            text.push_str(prior);
        }
        if let Some(pooling) = &self.pooling {
            let _ = write!(
                text,
                "; pooled over {} imputations by {} from {}",
                pooling.imputations, pooling.method, pooling.source
            );
        }
        let _ = write!(text, "; provenance digest {}", digest_hex(&self.digest()));
        text
    }

    /// Canonical digest of the record.
    #[must_use]
    pub fn digest(&self) -> [u8; 32] {
        let mut writer = antecedent_core::CanonicalWriter::new("antecedent.structure_provenance");
        writer
            .text(&self.method)
            .text(&self.inference)
            .text(&self.discovered_class)
            .bytes(&self.query)
            .text(&self.search_bounds)
            .bytes(&self.data_snapshot)
            .bytes(&self.program)
            .bytes(&self.claim)
            .text(&self.review)
            .word(self.resolved_marks);
        // Written only when declared, so a record of a search without one keeps its digest.
        if let Some(statement) = &self.structure_prior {
            writer.text(statement);
        }
        // Likewise written only for a pooled posterior.
        if let Some(pooling) = &self.pooling {
            writer
                .text("pooled")
                .text(&pooling.method)
                .word(pooling.imputations)
                .text(&pooling.source);
        }
        writer.finish()
    }
}

pub(crate) fn digest_hex(bytes: &[u8; 32]) -> String {
    use std::fmt::Write as _;
    bytes.iter().fold(String::with_capacity(64), |mut out, byte| {
        let _ = write!(out, "{byte:02x}");
        out
    })
}

impl AcceptedGraph {
    fn from_kind(kind: GraphKind, algorithm_id: Option<Arc<str>>) -> Self {
        Self { kind, version: 1, algorithm_id, schema_names: None, provenance: None }
    }

    /// Record the compiled search and review this structure came from.
    #[must_use]
    pub fn with_provenance(mut self, provenance: Arc<StructureProvenance>) -> Self {
        self.provenance = Some(provenance);
        self
    }

    /// The compiled search and review this structure came from, when it was
    /// accepted from a compiled discovery.
    #[must_use]
    pub fn provenance(&self) -> Option<&StructureProvenance> {
        self.provenance.as_deref()
    }

    /// The shared provenance record, for a contract that carries it.
    pub(crate) fn provenance_shared(&self) -> Option<Arc<StructureProvenance>> {
        self.provenance.clone()
    }

    /// Accept an already-directed static DAG. Cannot fail: a [`Dag`] has no undirected
    /// or circle marks by construction.
    #[must_use]
    pub fn dag(g: Dag) -> Self {
        Self::from_kind(GraphKind::Dag(g), None)
    }

    /// Accept a static ADMG. Cannot fail: bidirected edges are latent-confounder
    /// information, not pending review.
    #[must_use]
    pub fn admg(g: Admg) -> Self {
        Self::from_kind(GraphKind::Admg(g), None)
    }

    /// Accept a static PAG. Cannot fail: circle marks are information (ambiguity the
    /// class-aware identifier is designed to handle), not incompleteness.
    #[must_use]
    pub fn pag(g: Pag) -> Self {
        Self::from_kind(GraphKind::Pag(g), None)
    }

    /// Accept an already-directed temporal DAG. Cannot fail, for the same reason as
    /// [`Self::dag`].
    #[must_use]
    pub fn temporal_dag(g: TemporalDag) -> Self {
        Self::from_kind(GraphKind::TemporalDag(g), None)
    }

    /// Accept a temporal PAG.
    ///
    /// Circle marks are the incomplete class. Bidirected and conflict marks
    /// fail later at the completion sampler, matching static [`Self::pag`].
    #[must_use]
    pub fn temporal_pag(g: TemporalPag) -> Self {
        Self::from_kind(GraphKind::TemporalPag(g), None)
    }

    /// Accept a temporal ADMG. Cannot fail: bidirected edges are latent-confounder
    /// information, not pending review.
    #[must_use]
    pub fn temporal_admg(g: TemporalAdmg) -> Self {
        Self::from_kind(GraphKind::TemporalAdmg(g), None)
    }

    /// Create a schema-bound randomized-trial source with no graph structure.
    #[must_use]
    pub(crate) fn randomized_trial(schema: &CausalSchema) -> Self {
        let mut value = Self::from_kind(GraphKind::RandomizedTrial, None);
        value.schema_names = Some(Arc::from(
            schema.variables().iter().map(|v| Arc::clone(&v.name)).collect::<Vec<_>>(),
        ));
        value
    }

    /// Accept a static CPDAG.
    ///
    /// Undirected marks are the Markov equivalence class: the class-aware ATE
    /// identifier consumes them. Conflict (`x-x`) marks are not a MEC and still
    /// block acceptance.
    ///
    /// # Errors
    ///
    /// [`CausalError::ReviewRequired`] when conflict marks remain.
    pub fn cpdag(g: Cpdag) -> Result<Self, CausalError> {
        let pending = g.conflict_edge_count();
        if pending > 0 {
            let edges = pending_cpdag_marks(&g);
            return Err(CausalError::review_required(
                ReviewKind::StaticCpdag,
                None::<String>,
                pending,
                edges,
                "CPDAG carries conflict marks",
                "resolve orientation conflicts, or supply a Cpdag without x-x edges",
            ));
        }
        Ok(Self::from_kind(GraphKind::Cpdag(g), None))
    }

    /// Accept a temporal CPDAG.
    ///
    /// Undirected marks are the Markov equivalence class: the class-aware
    /// pulse identifier consumes them. Conflict (`x-x`) marks still block.
    ///
    /// # Errors
    ///
    /// [`CausalError::ReviewRequired`] when conflict marks remain.
    pub fn temporal_cpdag(g: TemporalCpdag) -> Result<Self, CausalError> {
        let pending = g.conflict_edge_count();
        if pending > 0 {
            let edges = pending_temporal_cpdag_marks(&g);
            return Err(CausalError::review_required(
                ReviewKind::TemporalCpdag,
                None::<String>,
                pending,
                edges,
                "temporal CPDAG carries conflict marks",
                "resolve orientation conflicts, or supply a TemporalCpdag without x-x edges",
            ));
        }
        Ok(Self::from_kind(GraphKind::TemporalCpdag(g), None))
    }

    /// Complete a discovery review artifact into an accepted structure.
    ///
    /// This is the path for discovery output (`DagReview`, `CpdagReview`, `PagReview`,
    /// and their temporal counterparts): it requires the human sign-off the review
    /// artifact tracks, not just structural completeness.
    ///
    /// # Errors
    ///
    /// [`CausalError::ReviewRequired`] when pending edges or unresolved marks remain.
    pub fn accept<R: IntoAccepted>(review: R) -> Result<Self, CausalError> {
        review.into_accepted()
    }

    /// Which graph class this value holds.
    #[must_use]
    pub fn class(&self) -> GraphClass {
        self.graph_ref().class()
    }

    /// Borrow the held graph as a typed view.
    ///
    /// Match on this once instead of testing [`Self::class`] and then unwrapping the
    /// matching `as_*` accessor: the variant carries the graph, so no arm can name a
    /// class without receiving that class's graph.
    #[must_use]
    pub fn graph_ref(&self) -> GraphRef<'_> {
        match &self.kind {
            GraphKind::Dag(g) => GraphRef::Dag(g),
            GraphKind::Admg(g) => GraphRef::Admg(g),
            GraphKind::Cpdag(g) => GraphRef::Cpdag(g),
            GraphKind::Pag(g) => GraphRef::Pag(g),
            GraphKind::TemporalDag(g) => GraphRef::TemporalDag(g),
            GraphKind::TemporalCpdag(g) => GraphRef::TemporalCpdag(g),
            GraphKind::TemporalPag(g) => GraphRef::TemporalPag(g),
            GraphKind::TemporalAdmg(g) => GraphRef::TemporalAdmg(g),
            GraphKind::RandomizedTrial => GraphRef::RandomizedTrial,
        }
    }

    /// Monotonic version, starting at 1. Bumped by [`Self::replace`].
    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }

    /// Discovery algorithm id, when this value came from a review artifact.
    /// `None` when the structure was asserted directly (`dag`, `cpdag`, …).
    #[must_use]
    pub fn algorithm_id(&self) -> Option<&str> {
        self.algorithm_id.as_deref()
    }

    /// Record the discovery algorithm of a structure accepted from a review
    /// artifact and held outside this value (for example a language binding's
    /// accepted-graph handle that re-binds the same structure).
    ///
    /// Provenance only: the identification and program digests exclude it,
    /// so recording it never changes those identities.
    #[must_use]
    pub fn with_discovery_algorithm(mut self, algorithm_id: impl Into<Arc<str>>) -> Self {
        self.algorithm_id = Some(algorithm_id.into());
        self
    }

    /// Borrow the DAG when [`Self::class`] is [`GraphClass::Dag`].
    #[must_use]
    pub fn as_dag(&self) -> Option<&Dag> {
        match &self.kind {
            GraphKind::Dag(g) => Some(g),
            _ => None,
        }
    }

    /// Borrow the ADMG when [`Self::class`] is [`GraphClass::Admg`].
    #[must_use]
    pub fn as_admg(&self) -> Option<&Admg> {
        match &self.kind {
            GraphKind::Admg(g) => Some(g),
            _ => None,
        }
    }

    /// Borrow the CPDAG when [`Self::class`] is [`GraphClass::Cpdag`].
    #[must_use]
    pub fn as_cpdag(&self) -> Option<&Cpdag> {
        match &self.kind {
            GraphKind::Cpdag(g) => Some(g),
            _ => None,
        }
    }

    /// Borrow the PAG when [`Self::class`] is [`GraphClass::Pag`].
    #[must_use]
    pub fn as_pag(&self) -> Option<&Pag> {
        match &self.kind {
            GraphKind::Pag(g) => Some(g),
            _ => None,
        }
    }

    /// Borrow the temporal DAG when [`Self::class`] is [`GraphClass::TemporalDag`].
    #[must_use]
    pub fn as_temporal_dag(&self) -> Option<&TemporalDag> {
        match &self.kind {
            GraphKind::TemporalDag(g) => Some(g),
            _ => None,
        }
    }

    /// Borrow the temporal CPDAG when [`Self::class`] is [`GraphClass::TemporalCpdag`].
    #[must_use]
    pub fn as_temporal_cpdag(&self) -> Option<&TemporalCpdag> {
        match &self.kind {
            GraphKind::TemporalCpdag(g) => Some(g),
            _ => None,
        }
    }

    /// Borrow the temporal PAG when [`Self::class`] is [`GraphClass::TemporalPag`].
    #[must_use]
    pub fn as_temporal_pag(&self) -> Option<&TemporalPag> {
        match &self.kind {
            GraphKind::TemporalPag(g) => Some(g),
            _ => None,
        }
    }

    /// Borrow the temporal ADMG when [`Self::class`] is [`GraphClass::TemporalAdmg`].
    #[must_use]
    pub fn as_temporal_admg(&self) -> Option<&TemporalAdmg> {
        match &self.kind {
            GraphKind::TemporalAdmg(g) => Some(g),
            _ => None,
        }
    }

    /// Produce a new accepted structure that supersedes this one, bumping the version.
    ///
    /// `next`'s own class, contents, and algorithm id are kept; only the version
    /// counter is derived from `self` (`self.version() + 1`). Use this to thread
    /// provenance through re-identification after an incremental structure update.
    #[must_use]
    pub fn replace(&self, next: AcceptedGraph) -> AcceptedGraph {
        AcceptedGraph {
            kind: next.kind,
            version: self.version + 1,
            algorithm_id: next.algorithm_id,
            schema_names: next.schema_names,
            provenance: next.provenance,
        }
    }

    /// Bind this structure to the schema its node indices refer to.
    ///
    /// Graph nodes are positional (`DenseNodeId(i)` is `VariableId(i)`), so a structure
    /// built against one schema is silently meaningless against another with the same
    /// shape. Binding lets [`crate::StudyBuilder::build`] refuse that.
    #[must_use]
    pub fn with_schema(mut self, schema: &CausalSchema) -> Self {
        let names: Arc<[Arc<str>]> =
            schema.variables().iter().map(|v| Arc::clone(&v.name)).collect();
        self.schema_names = Some(names);
        self
    }

    /// Bind this structure to the ordered variable names its node indices refer to.
    #[must_use]
    pub(crate) fn with_variable_names(mut self, names: &[String]) -> Self {
        self.schema_names = Some(names.iter().map(|name| Arc::from(name.as_str())).collect());
        self
    }

    /// Ordered variable names this structure is bound to, if any.
    #[must_use]
    pub fn variable_names(&self) -> Option<&[Arc<str>]> {
        self.schema_names.as_deref()
    }
}

impl From<Dag> for AcceptedGraph {
    fn from(g: Dag) -> Self {
        Self::dag(g)
    }
}

impl From<Admg> for AcceptedGraph {
    fn from(g: Admg) -> Self {
        Self::admg(g)
    }
}

impl From<Pag> for AcceptedGraph {
    // Circles are information, not incompleteness: a PAG converts unconditionally.
    fn from(g: Pag) -> Self {
        Self::pag(g)
    }
}

impl From<Cpdag> for AcceptedGraph {
    // Undirected marks are the MEC, not incompleteness. Conflict marks fail later
    // at identification (`CpdagCompletionSampler` refuses them).
    fn from(g: Cpdag) -> Self {
        Self::from_kind(GraphKind::Cpdag(g), None)
    }
}

impl From<TemporalDag> for AcceptedGraph {
    fn from(g: TemporalDag) -> Self {
        Self::temporal_dag(g)
    }
}

impl From<TemporalCpdag> for AcceptedGraph {
    fn from(g: TemporalCpdag) -> Self {
        Self::from_kind(GraphKind::TemporalCpdag(g), None)
    }
}

impl From<TemporalPag> for AcceptedGraph {
    fn from(g: TemporalPag) -> Self {
        Self::from_kind(GraphKind::TemporalPag(g), None)
    }
}

impl From<TemporalAdmg> for AcceptedGraph {
    fn from(g: TemporalAdmg) -> Self {
        Self::temporal_admg(g)
    }
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for antecedent_graph::DagReview {}
    impl Sealed for antecedent_graph::CpdagReview {}
    impl Sealed for antecedent_graph::PagReview {}
    impl Sealed for antecedent_graph::TemporalGraphReview {}
    impl Sealed for antecedent_graph::TemporalCpdagReview {}
    impl Sealed for antecedent_graph::TemporalPagReview {}
}

/// Discovery review artifacts that can complete into an [`AcceptedGraph`].
///
/// Sealed: only the review artifacts in `antecedent-graph` may be accepted — this is
/// not an extension point for arbitrary caller types.
pub trait IntoAccepted: sealed::Sealed {
    /// Complete the review into an accepted structure.
    ///
    /// # Errors
    ///
    /// Unresolved marks remain (pending edges, undirected marks, or unreviewed circles,
    /// depending on the artifact).
    fn into_accepted(self) -> Result<AcceptedGraph, CausalError>;
}

/// What an incomplete single-guard review reports: its kind, message, and hint.
struct IncompleteReview {
    kind: ReviewKind,
    message: &'static str,
    hint: &'static str,
}

/// Shared scaffolding for the single-guard review completions (`DagReview`,
/// `PagReview`, and their temporal twins): reject an incomplete review with a
/// structured [`CausalError::ReviewRequired`], else accept `kind`.
///
/// The differing pieces are passed in: the review's completeness, its pending count
/// and already-materialised pending edges, the [`GraphKind`] to accept, the algorithm
/// id, and the review's `kind` / message / hint strings (reproduced verbatim per
/// review). `pending_edges` is materialised by the caller before the graph is moved
/// into `kind`; it is only read on the incomplete path, exactly as before.
fn accept_single_guard(
    complete: bool,
    pending_count: usize,
    pending_edges: Vec<PendingEdge>,
    kind: GraphKind,
    algorithm: Arc<str>,
    incomplete: &IncompleteReview,
) -> Result<AcceptedGraph, CausalError> {
    if !complete {
        return Err(CausalError::review_required(
            incomplete.kind,
            Some(algorithm.to_string()),
            pending_count,
            pending_edges,
            incomplete.message,
            incomplete.hint,
        ));
    }
    Ok(AcceptedGraph::from_kind(kind, Some(algorithm)))
}

impl IntoAccepted for DagReview {
    fn into_accepted(self) -> Result<AcceptedGraph, CausalError> {
        accept_single_guard(
            self.is_complete(),
            self.pending_edges.len(),
            pending_directed(&self.pending_edges),
            GraphKind::Dag(self.graph),
            self.algorithm,
            &IncompleteReview {
                kind: ReviewKind::StaticDag,
                message: "static DAG discovery review incomplete: pending directed edges remain",
                hint: "accept pending directed edges or supply a fully oriented Dag",
            },
        )
    }
}

impl IntoAccepted for CpdagReview {
    fn into_accepted(self) -> Result<AcceptedGraph, CausalError> {
        if !self.pending_edges.is_empty() {
            let pending = self.pending_edges.len();
            let edges = pending_directed(&self.pending_edges);
            return Err(CausalError::review_required(
                ReviewKind::StaticCpdag,
                Some(self.algorithm.to_string()),
                pending,
                edges,
                "static CPDAG review incomplete: pending directed edges remain",
                "accept pending directed edges; undirected marks are the CPDAG class \
                 and do not require orientation",
            ));
        }
        if self.graph.conflict_edge_count() > 0 {
            let pending = self.graph.conflict_edge_count();
            let edges = pending_cpdag_marks(&self.graph);
            return Err(CausalError::review_required(
                ReviewKind::StaticCpdag,
                Some(self.algorithm.to_string()),
                pending,
                edges,
                "static CPDAG review incomplete: conflict marks remain",
                "resolve orientation conflicts before accepting the CPDAG",
            ));
        }
        Ok(AcceptedGraph::from_kind(GraphKind::Cpdag(self.graph), Some(self.algorithm)))
    }
}

impl IntoAccepted for PagReview {
    fn into_accepted(self) -> Result<AcceptedGraph, CausalError> {
        let edges = pending_pag_circles(&self.graph, &self.pending_circles);
        accept_single_guard(
            self.is_complete(),
            self.pending_circles.len(),
            edges,
            GraphKind::Pag(self.graph),
            self.algorithm,
            &IncompleteReview {
                kind: ReviewKind::StaticPag,
                message: "static PAG review incomplete: circle-bearing edges remain unreviewed",
                hint: "resolve circle marks, or call AcceptedGraph::pag(graph) directly — \
             circles are safe input for generalized adjustment",
            },
        )
    }
}

impl IntoAccepted for TemporalGraphReview {
    fn into_accepted(self) -> Result<AcceptedGraph, CausalError> {
        accept_single_guard(
            self.is_complete(),
            self.pending_edges.len(),
            pending_directed_temporal(&self.pending_edges),
            GraphKind::TemporalDag(self.graph),
            self.algorithm,
            &IncompleteReview {
                kind: ReviewKind::TemporalDag,
                message: "temporal DAG discovery review incomplete: pending edges remain",
                hint: "accept pending edges or supply a fully oriented TemporalDag",
            },
        )
    }
}

impl IntoAccepted for TemporalCpdagReview {
    fn into_accepted(self) -> Result<AcceptedGraph, CausalError> {
        if !self.pending_edges.is_empty() {
            let pending = self.pending_edges.len();
            let edges = pending_directed_temporal(&self.pending_edges);
            return Err(CausalError::review_required(
                ReviewKind::TemporalCpdag,
                Some(self.algorithm.to_string()),
                pending,
                edges,
                "temporal CPDAG review incomplete: pending directed edges remain",
                "accept pending directed edges; undirected marks are the TemporalCpdag \
                 class and do not require orientation",
            ));
        }
        if self.graph.conflict_edge_count() > 0 {
            let pending = self.graph.conflict_edge_count();
            let edges = pending_temporal_cpdag_marks(&self.graph);
            return Err(CausalError::review_required(
                ReviewKind::TemporalCpdag,
                Some(self.algorithm.to_string()),
                pending,
                edges,
                "temporal CPDAG review incomplete: conflict marks remain",
                "resolve orientation conflicts before accepting the TemporalCpdag",
            ));
        }
        Ok(AcceptedGraph::from_kind(GraphKind::TemporalCpdag(self.graph), Some(self.algorithm)))
    }
}

impl IntoAccepted for TemporalPagReview {
    fn into_accepted(self) -> Result<AcceptedGraph, CausalError> {
        let edges = pending_temporal_pag_circles(&self.graph, &self.pending_circles);
        accept_single_guard(
            self.is_complete(),
            self.pending_circles.len(),
            edges,
            GraphKind::TemporalPag(self.graph),
            self.algorithm,
            &IncompleteReview {
                kind: ReviewKind::TemporalPag,
                message: "temporal PAG review incomplete: circle-bearing edges remain unreviewed",
                hint: "resolve circle marks, or call AcceptedGraph::temporal_pag(graph) directly — \
             circles are safe input for generalized adjustment",
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use antecedent_core::VariableId;
    use antecedent_graph::DenseNodeId;

    use super::*;

    fn toy_dag() -> Dag {
        let mut g = Dag::with_variables(2);
        g.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        g
    }

    #[test]
    fn an_accepted_dag_starts_at_version_one_without_an_algorithm_and_replace_bumps_it() {
        let accepted = AcceptedGraph::from(toy_dag());
        assert_eq!(accepted.class(), GraphClass::Dag);
        assert_eq!(accepted.version(), 1);
        assert!(accepted.algorithm_id().is_none());
        assert!(accepted.as_dag().is_some());

        let second = accepted.replace(AcceptedGraph::from(toy_dag()));
        assert_eq!(second.version(), 2);
        assert_eq!(accepted.version(), 1);
    }

    #[test]
    fn incomplete_cpdag_review_reports_pending_directed_edges() {
        let mut g = Cpdag::with_variables(2);
        g.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        let review = CpdagReview::from_cpdag(g, "pc");
        let err = AcceptedGraph::accept(review).unwrap_err();
        match err {
            CausalError::ReviewRequired { kind, pending_edge_count, pending_edges, .. } => {
                assert_eq!(kind, ReviewKind::StaticCpdag);
                assert!(pending_edge_count > 0);
                assert_eq!(pending_edges.len(), pending_edge_count);
                let edge = &pending_edges[0];
                assert_eq!(edge.at_source, "tail");
                assert_eq!(edge.at_target, "arrow");
                assert!(!edge.source.is_empty());
                assert!(!edge.target.is_empty());
            }
            other => panic!("expected ReviewRequired, got {other:?}"),
        }
    }

    #[test]
    fn undirected_cpdag_review_accepts_without_orientation() {
        let mut g = Cpdag::with_variables(2);
        g.insert_undirected(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        let accepted = AcceptedGraph::accept(CpdagReview::from_cpdag(g, "pc")).unwrap();
        assert_eq!(accepted.class(), GraphClass::Cpdag);
        assert_eq!(accepted.as_cpdag().unwrap().undirected_edge_count(), 1);
    }

    #[test]
    fn resolved_cpdag_review_accepts_with_algorithm_id() {
        let mut g = Cpdag::with_variables(2);
        g.insert_undirected(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        let review = CpdagReview::from_cpdag(g, "pc")
            .orient_edge(VariableId::from_raw(0), VariableId::from_raw(1))
            .unwrap()
            .accept_edge(VariableId::from_raw(0), VariableId::from_raw(1));
        let accepted = AcceptedGraph::accept(review).unwrap();
        assert_eq!(accepted.class(), GraphClass::Cpdag);
        assert_eq!(accepted.algorithm_id(), Some("pc"));
    }
}
