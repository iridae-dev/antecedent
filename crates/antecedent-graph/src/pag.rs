//! Partial ancestral graphs (PAGs) with circle marks.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::{Arc, OnceLock};

use antecedent_core::VariableId;

use crate::admg::Admg;
use crate::directed::StaticLabels;
use crate::error::GraphError;
use crate::marked_storage::{self, AdjEntry};
use crate::msep::TripleIndex;
use crate::types::{DenseNodeId, Endpoint, MarkedEdge, MiddleMark, NodeRef};
use crate::workspace::GraphWorkspace;

/// More members than this are re-enumerated per query instead of being retained.
const MAX_CACHED_CLASS_MEMBERS: usize = 1024;

/// The MAGs a PAG's marks represent, as ADMGs.
#[derive(Clone, Debug)]
pub(crate) enum ClassMembers {
    /// The completion audit refuses this graph (too many circles, or no valid member).
    Refused,
    Cached(Arc<[Admg]>),
    /// Too many members to retain; enumerate again when needed.
    Uncached,
}

/// Lazily built [`ClassMembers`]; it never takes part in equality and every mutation clears it.
#[derive(Clone, Debug, Default)]
struct ClassMembersCache(OnceLock<ClassMembers>);

impl PartialEq for ClassMembersCache {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Eq for ClassMembersCache {}

/// The packed adjacency depends on the ordered marks, never on a query's conditioning set.
#[derive(Clone, Default)]
struct TripleIndexCache(OnceLock<Arc<TripleIndex>>);

impl PartialEq for TripleIndexCache {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Eq for TripleIndexCache {}

/// How to reverse one [`Pag::set_marks_undoable`]: the edge's previous marks and its
/// positions in the adjacency lists of its two endpoints.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MarksUndo {
    previous: MarkedEdge,
    slots: (usize, usize),
}

/// Scratch and answers for [`Pag::possible_descendant_in`] across one query's paths.
#[cfg(test)]
#[derive(Debug, Default)]
pub(crate) struct DescendantMemo {
    answer: Vec<Option<bool>>,
    seen: Vec<bool>,
    touched: Vec<DenseNodeId>,
    stack: Vec<DenseNodeId>,
}

/// Static PAG over variables .
#[derive(Clone, PartialEq, Eq)]
pub struct Pag {
    nodes: Vec<NodeRef>,
    static_labels: StaticLabels,
    adj: Vec<Vec<AdjEntry>>,
    members: ClassMembersCache,
    triple_index: TripleIndexCache,
}

impl std::fmt::Debug for Pag {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pag")
            .field("nodes", &self.nodes)
            .field("static_labels", &self.static_labels)
            .field("adj", &self.adj)
            .field("members", &self.members)
            .finish_non_exhaustive()
    }
}

impl Pag {
    pub(crate) fn triple_index(&self) -> &TripleIndex {
        self.triple_index.0.get_or_init(|| Arc::new(TripleIndex::new(self)))
    }

    fn invalidate_caches(&mut self) {
        self.members.0.take();
        self.triple_index.0.take();
    }

    /// Empty PAG.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            nodes: Vec::new(),
            static_labels: StaticLabels::default(),
            adj: Vec::new(),
            members: ClassMembersCache::default(),
            triple_index: TripleIndexCache::default(),
        }
    }

    /// One [`NodeRef::Unfolded`] node per slot of `indexer`, in dense order.
    /// The returned owner and its clones share the graph and admission lease.
    ///
    /// # Errors
    /// Cancellation, temporal limits, admission, or invalid coordinates.
    pub fn from_unfolding(
        indexer: &antecedent_core::TemporalIndexer,
    ) -> Result<crate::unfold_pag::UnfoldedTemporalPag, GraphError> {
        crate::temporal_pag::TemporalPag::empty().unfold(indexer.clone())
    }

    /// Construct the same admitted window under the caller's context and cumulative budget.
    ///
    /// # Errors
    /// Cancellation, temporal limits, admission, or invalid coordinates.
    pub fn from_unfolding_within(
        indexer: &antecedent_core::TemporalIndexer,
        budget: &mut antecedent_core::TemporalBudget,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<crate::unfold_pag::UnfoldedTemporalPag, GraphError> {
        crate::temporal_pag::TemporalPag::empty().unfold_within(indexer.clone(), budget, ctx)
    }

    /// Build inside `TemporalPag::unfold_within` after it has admitted this allocation.
    pub(crate) fn from_unfolding_admitted(
        indexer: &antecedent_core::TemporalIndexer,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Self, GraphError> {
        use antecedent_core::TemporalMaterializationError as T;
        if ctx.cancellation.is_cancelled() {
            return Err(T::Cancelled.into());
        }
        let mut g = Self::empty();
        g.nodes.try_reserve_exact(indexer.dense_len()).map_err(|_| T::Allocation)?;
        g.adj.try_reserve_exact(indexer.dense_len()).map_err(|_| T::Allocation)?;
        for dense in 0..indexer.dense_len() {
            if ctx.cancellation.is_cancelled() {
                return Err(T::Cancelled.into());
            }
            let key = indexer
                .key_of(u32::try_from(dense).map_err(|_| GraphError::TooManyNodes)?)
                .map_err(|_| GraphError::TooManyNodes)?;
            g.add_node(NodeRef::Unfolded { variable: key.variable, offset: key.offset })?;
        }
        Ok(g)
    }

    /// One static node per variable `0..n`.
    #[must_use]
    pub fn with_variables(n: u32) -> Self {
        let mut g = Self::empty();
        for i in 0..n {
            let _ = g.add_node(NodeRef::Static(VariableId::from_raw(i)));
        }
        g
    }

    /// Schema-aligned PAG with named directed edges (`VariableId` raw == dense id).
    ///
    /// # Errors
    ///
    /// Unknown names or invalid inserts.
    pub fn from_named_edges(
        schema: &antecedent_core::CausalSchema,
        edges: &[(&str, &str)],
    ) -> Result<Self, GraphError> {
        let n = crate::named::schema_node_count(schema)?;
        let mut g = Self::with_variables(n);
        for &(from_name, to_name) in edges {
            let (from, to) = crate::named::resolve_named_edge(schema, from_name, to_name)?;
            g.insert_directed(from, to)?;
        }
        Ok(g)
    }

    /// Node count.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Whether empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Nodes in dense order.
    #[must_use]
    pub fn nodes(&self) -> &[NodeRef] {
        &self.nodes
    }

    /// Add a static node.
    ///
    /// # Errors
    ///
    /// Non-static, a `Static` label an earlier node carries, or capacity.
    pub fn add_node(&mut self, node: NodeRef) -> Result<DenseNodeId, GraphError> {
        if !node.is_static_graph_node() {
            return Err(GraphError::InvalidEndpoints {
                message: "Pag accepts only Static or Unfolded nodes",
            });
        }
        let id = u32::try_from(self.nodes.len()).map_err(|_| GraphError::TooManyNodes)?;
        self.static_labels.claim(node)?;
        self.nodes.push(node);
        self.adj.push(Vec::new());
        self.invalidate_caches();
        Ok(DenseNodeId::from_raw(id))
    }

    pub(crate) fn validate_node(&self, id: DenseNodeId) -> Result<(), GraphError> {
        crate::types::validate_node_index(self.node_count(), id)
    }

    /// Whether marks are legal for a PAG (any Tail/Arrow/Circle/Conflict pair on distinct nodes).
    ///
    /// Structural constraints (duplicates, directed cycles) are checked on insert.
    #[must_use]
    pub const fn is_pag_legal(edge: MarkedEdge) -> bool {
        edge.a.raw() != edge.b.raw()
    }

    /// Insert a PAG-legal marked edge.
    ///
    /// # Errors
    ///
    /// Unknown nodes, duplicates, self-loops, or directed cycles from arrowheads.
    pub fn insert_marked(&mut self, edge: MarkedEdge) -> Result<(), GraphError> {
        if !Self::is_pag_legal(edge) {
            return Err(GraphError::InvalidEndpoints { message: "Pag rejects self-loops" });
        }
        self.validate_node(edge.a)?;
        self.validate_node(edge.b)?;
        if edge.a == edge.b {
            return Err(GraphError::InvalidEndpoints { message: "Pag rejects self-loops" });
        }
        self.invalidate_caches();
        marked_storage::insert_marked_finish(&mut self.adj, edge)
    }

    /// Directed `from -> to`.
    ///
    /// # Errors
    ///
    /// See [`Self::insert_marked`].
    pub fn insert_directed(
        &mut self,
        from: DenseNodeId,
        to: DenseNodeId,
    ) -> Result<(), GraphError> {
        self.insert_marked(MarkedEdge::directed(from, to))
    }

    /// Circle-arrow `from o→ to`.
    ///
    /// # Errors
    ///
    /// See [`Self::insert_marked`].
    pub fn insert_circle_arrow(
        &mut self,
        from: DenseNodeId,
        to: DenseNodeId,
    ) -> Result<(), GraphError> {
        self.insert_marked(MarkedEdge {
            a: from,
            b: to,
            at_a: Endpoint::Circle,
            at_b: Endpoint::Arrow,
            middle: MiddleMark::Empty,
        })
    }

    /// Circle-circle `a o–o b`.
    ///
    /// # Errors
    ///
    /// See [`Self::insert_marked`].
    pub fn insert_circle_circle(
        &mut self,
        a: DenseNodeId,
        b: DenseNodeId,
    ) -> Result<(), GraphError> {
        let (a, b) = if a.raw() <= b.raw() { (a, b) } else { (b, a) };
        self.insert_marked(MarkedEdge {
            a,
            b,
            at_a: Endpoint::Circle,
            at_b: Endpoint::Circle,
            middle: MiddleMark::Empty,
        })
    }

    /// Bidirected `a ↔ b`.
    ///
    /// # Errors
    ///
    /// See [`Self::insert_marked`].
    pub fn insert_bidirected(&mut self, a: DenseNodeId, b: DenseNodeId) -> Result<(), GraphError> {
        self.insert_marked(MarkedEdge::bidirected(a, b))
    }

    /// Whether any edge exists between `a` and `b`.
    #[must_use]
    pub fn has_edge(&self, a: DenseNodeId, b: DenseNodeId) -> bool {
        self.edge_between(a, b).is_some()
    }

    /// Marked edge between `a` and `b` if present.
    #[must_use]
    pub fn edge_between(&self, a: DenseNodeId, b: DenseNodeId) -> Option<MarkedEdge> {
        marked_storage::edge_between(&self.adj, a, b)
    }

    /// Neighbors with marks.
    pub fn neighbors(
        &self,
        id: DenseNodeId,
    ) -> impl Iterator<Item = (DenseNodeId, Endpoint, Endpoint)> + '_ {
        marked_storage::neighbors(&self.adj, id)
    }

    /// Set marks on an existing edge (from `a`'s perspective).
    ///
    /// # Errors
    ///
    /// Missing edge or cycle after orientation.
    pub fn set_marks(
        &mut self,
        a: DenseNodeId,
        b: DenseNodeId,
        at_a: Endpoint,
        at_b: Endpoint,
    ) -> Result<(), GraphError> {
        self.validate_node(a)?;
        self.validate_node(b)?;
        if !self.has_edge(a, b) {
            return Err(GraphError::UnknownNode { id: a.raw() });
        }
        let previous =
            marked_storage::edge_between(&self.adj, a, b).expect("edge present after has_edge");
        self.invalidate_caches();
        marked_storage::set_marks_finish(&mut self.adj, a, b, at_a, at_b, previous)
    }

    /// [`Self::set_marks`] that records how to reverse it in `undo`, whenever the graph may
    /// have changed: a mark update in place, a completed directed edge moved to the end of both
    /// adjacency lists, or a cycle rejection that restored the marks there.
    ///
    /// [`Self::undo_marks`] applied to the records in reverse order returns the graph to the
    /// state it had, adjacency order included, so a search can try assignments on one graph
    /// instead of a copy per attempt.
    pub(crate) fn set_marks_undoable(
        &mut self,
        a: DenseNodeId,
        b: DenseNodeId,
        (at_a, at_b): (Endpoint, Endpoint),
        undo: &mut Vec<MarksUndo>,
    ) -> Result<(), GraphError> {
        self.validate_node(a)?;
        self.validate_node(b)?;
        let (Some(slot_a), Some(slot_b)) = (
            self.adj[a.as_usize()].iter().position(|e| e.neighbor == b),
            self.adj[b.as_usize()].iter().position(|e| e.neighbor == a),
        ) else {
            return Err(GraphError::UnknownNode { id: a.raw() });
        };
        let previous =
            marked_storage::edge_between(&self.adj, a, b).expect("edge present at its slot");
        undo.push(MarksUndo { previous, slots: (slot_a, slot_b) });
        self.invalidate_caches();
        marked_storage::set_marks_finish(&mut self.adj, a, b, at_a, at_b, previous)
    }

    /// Reverse one [`Self::set_marks_undoable`] record: the edge returns to its previous marks
    /// at its previous position in both adjacency lists. Records must be undone last first.
    pub(crate) fn undo_marks(&mut self, undo: MarksUndo) {
        let MarksUndo { previous, slots: (slot_a, slot_b) } = undo;
        let (a, b) = (previous.a, previous.b);
        for (node, other, slot, entry) in [
            (a, b, slot_a, AdjEntry::new(b, previous.at_a, previous.at_b, previous.middle)),
            (b, a, slot_b, AdjEntry::new(a, previous.at_b, previous.at_a, previous.middle)),
        ] {
            let list = &mut self.adj[node.as_usize()];
            if let Some(at) = list.iter().position(|e| e.neighbor == other) {
                list.remove(at);
            }
            list.insert(slot.min(list.len()), entry);
        }
        self.invalidate_caches();
    }

    /// Mark an existing edge as an `x-x` conflict ([`Endpoint::Conflict`]–[`Endpoint::Conflict`]).
    ///
    /// # Errors
    ///
    /// Missing edge or unknown nodes.
    pub fn mark_conflict(&mut self, a: DenseNodeId, b: DenseNodeId) -> Result<(), GraphError> {
        self.set_marks(a, b, Endpoint::Conflict, Endpoint::Conflict)
    }

    /// Remove an edge (both adjacency halves).
    ///
    /// # Errors
    ///
    /// Unknown nodes or missing edge.
    pub fn remove_edge(&mut self, a: DenseNodeId, b: DenseNodeId) -> Result<(), GraphError> {
        self.validate_node(a)?;
        self.validate_node(b)?;
        if self.edge_between(a, b).is_none() {
            return Err(GraphError::UnknownNode { id: a.raw() });
        }
        self.invalidate_caches();
        marked_storage::remove_edge(&mut self.adj, a, b);
        Ok(())
    }

    /// Directed children (definite Tail→Arrow from this node).
    #[must_use]
    pub fn directed_children(&self, id: DenseNodeId) -> Vec<DenseNodeId> {
        marked_storage::directed_children(&self.adj, id).collect()
    }

    /// Whether `from` reaches `to` via definite directed edges only.
    #[must_use]
    pub fn reaches_directed(&self, from: DenseNodeId, to: DenseNodeId) -> bool {
        let mut ws = GraphWorkspace::default();
        self.reaches_directed_with(&mut ws, from, to)
    }

    /// Directed reachability reusing a caller-owned workspace.
    #[must_use]
    pub fn reaches_directed_with(
        &self,
        ws: &mut GraphWorkspace,
        from: DenseNodeId,
        to: DenseNodeId,
    ) -> bool {
        marked_storage::reaches_directed(&self.adj, ws, from, to)
    }
}

/// Path whose every non-endpoint has definite collider or non-collider status.
///
/// A non-endpoint `V` between `A` and `B` is a definite collider when both path
/// edges have an arrowhead at `V`. It is a definite non-collider when a path
/// edge has a tail at `V`, or when the marks at `V` are not both arrowheads and
/// `A`, `B` are not adjacent (Zhang 2008 states this for circle-circle; a
/// remaining circle beside an arrowhead is covered by the same argument): an
/// unshielded triple that is not marked as a collider is a collider in no
/// member of the class. A conflict mark records
/// that the orientation is unknown, so it never yields a definite status.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DefiniteStatusPath {
    /// Ordered nodes on the path.
    pub nodes: Vec<DenseNodeId>,
}

/// Bounded enumeration of definite-status paths, with a truncation flag.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DefiniteStatusPathSearch {
    /// Paths found within the budget.
    pub paths: Vec<DefiniteStatusPath>,
    /// `true` if `max_paths` / `max_len` cut the search short (result may be incomplete).
    pub truncated: bool,
}

impl Pag {
    /// Enumerate definite-status paths from `x` to `y`, examining at most `max_paths`
    /// simple `x`-`y` paths (definite or not) of at most `max_len` nodes.
    ///
    /// # Errors
    ///
    /// Unknown nodes.
    pub fn definite_status_paths(
        &self,
        x: DenseNodeId,
        y: DenseNodeId,
        max_paths: usize,
        max_len: usize,
    ) -> Result<DefiniteStatusPathSearch, GraphError> {
        self.validate_node(x)?;
        self.validate_node(y)?;
        let mut out = Vec::new();
        if max_paths == 0 || max_len == 0 {
            return Ok(DefiniteStatusPathSearch { paths: out, truncated: true });
        }
        let mut capped = false;
        let mut examined = 0usize;
        let cut = self.walk_simple_paths(x, y, max_len, max_paths, |path| {
            if examined >= max_paths {
                capped = true;
                return false;
            }
            examined += 1;
            if self.path_is_definite_status(path) {
                out.push(DefiniteStatusPath { nodes: path.to_vec() });
            }
            true
        });
        Ok(DefiniteStatusPathSearch { paths: out, truncated: capped || cut })
    }

    /// Every MAG the marks represent, enumerated once per graph state.
    pub(crate) fn class_members(&self) -> ClassMembers {
        self.members
            .0
            .get_or_init(|| match self.build_class_members() {
                None => ClassMembers::Refused,
                Some(members) if members.len() > MAX_CACHED_CLASS_MEMBERS => ClassMembers::Uncached,
                Some(members) => ClassMembers::Cached(members.into()),
            })
            .clone()
    }

    /// Run the completion audit; `None` when it refuses the graph or cannot certify the
    /// enumerated members as the whole class (the audit was skipped or a search bound
    /// stopped the walk). Class-wide answers are drawn only from a certified class.
    pub(crate) fn build_class_members(&self) -> Option<Vec<Admg>> {
        let sampler = crate::completion::CompletionSampler::new(self.clone(), usize::MAX).ok()?;
        if sampler.class_audit_incomplete() {
            return None;
        }
        Some(sampler.map(|member| crate::completion::as_admg(&member.graph)).collect())
    }

    /// Depth-first walk over the simple paths from `x` to `y` of at most `max_len`
    /// nodes. `visit` returns `false` to stop. Returns whether `max_len` left a
    /// path unexplored.
    ///
    /// Paths are visited in the order of a stack search that pushes neighbours in
    /// adjacency order, i.e. last neighbour first.
    pub(crate) fn walk_simple_paths(
        &self,
        x: DenseNodeId,
        y: DenseNodeId,
        max_len: usize,
        max_paths: usize,
        mut visit: impl FnMut(&[DenseNodeId]) -> bool,
    ) -> bool {
        let mut cut = false;
        let visit_budget = max_paths.saturating_mul(max_len).saturating_mul(16);
        let mut visits = 0usize;
        let mut on_path = vec![false; self.node_count()];
        let mut path = vec![x];
        on_path[x.as_usize()] = true;
        // A node at the length limit is not expanded; it flags a cut when it has an
        // onward neighbour.
        let leaf_cut = |node: DenseNodeId, on_path: &[bool]| {
            self.adj_of(node).iter().any(|e| !on_path[e.neighbor.as_usize()])
        };
        if max_len <= 1 {
            return leaf_cut(x, &on_path);
        }
        // Next neighbour index to try per path node, counted down from the end.
        let mut cursor = vec![self.adj_of(x).len()];
        while let Some(&last) = path.last() {
            let top = cursor.len() - 1;
            if cursor[top] == 0 {
                on_path[last.as_usize()] = false;
                path.pop();
                cursor.pop();
                continue;
            }
            cursor[top] -= 1;
            let nbr = self.adj_of(last)[cursor[top]].neighbor;
            if on_path[nbr.as_usize()] {
                continue;
            }
            path.push(nbr);
            if nbr == y {
                let keep_going = visit(&path);
                path.pop();
                if !keep_going {
                    break;
                }
                continue;
            }
            if path.len() >= max_len {
                on_path[nbr.as_usize()] = true;
                cut |= leaf_cut(nbr, &on_path);
                on_path[nbr.as_usize()] = false;
                path.pop();
                continue;
            }
            if visits >= visit_budget {
                cut = true;
                break;
            }
            visits += 1;
            on_path[nbr.as_usize()] = true;
            cursor.push(self.adj_of(nbr).len());
        }
        cut
    }

    fn adj_of(&self, id: DenseNodeId) -> &[AdjEntry] {
        self.adj.get(id.as_usize()).map_or(&[], Vec::as_slice)
    }

    /// Marks at `v` on the path edges from `pred` and to `succ`.
    fn marks_at(
        &self,
        pred: DenseNodeId,
        v: DenseNodeId,
        succ: DenseNodeId,
    ) -> Option<(Endpoint, Endpoint)> {
        let e1 = self.edge_between(pred, v)?;
        let e2 = self.edge_between(v, succ)?;
        Some((if e1.a == v { e1.at_a } else { e1.at_b }, if e2.a == v { e2.at_a } else { e2.at_b }))
    }

    pub(crate) fn path_is_definite_status(&self, path: &[DenseNodeId]) -> bool {
        path.windows(3).all(|w| {
            let Some((from_pred, from_succ)) = self.marks_at(w[0], w[1], w[2]) else {
                return false;
            };
            let definite_collider = from_pred == Endpoint::Arrow && from_succ == Endpoint::Arrow;
            // Members keep the PAG's unshielded colliders and add none, so an
            // unshielded triple without two arrowheads is a non-collider in all
            // of them even when only one mark at `V` is a circle.
            let conflict = from_pred == Endpoint::Conflict || from_succ == Endpoint::Conflict;
            let definite_noncollider = from_pred == Endpoint::Tail
                || from_succ == Endpoint::Tail
                || (!conflict && !definite_collider && !self.has_edge(w[0], w[2]));
            definite_collider || definite_noncollider
        })
    }

    /// Whether some member of the class could have `path` m-connecting given `z`.
    ///
    /// Each non-endpoint is judged on its own marks: it may be a non-collider
    /// unless both marks are arrowheads, and it may be a collider unless a mark
    /// is a tail or the triple is unshielded and not marked as a collider. A
    /// possible collider is open when it, or a node it may be an ancestor of, is
    /// in `z`. Every path that is m-connecting in a member passes this test, so
    /// the absence of such a path certifies separation in every member.
    #[cfg(test)]
    pub(crate) fn path_possibly_active_given(
        &self,
        path: &[DenseNodeId],
        z: &[DenseNodeId],
        memo: &mut DescendantMemo,
    ) -> bool {
        let unknown = |m: Endpoint| matches!(m, Endpoint::Circle | Endpoint::Conflict);
        path.windows(3).all(|w| {
            let Some((from_pred, from_succ)) = self.marks_at(w[0], w[1], w[2]) else {
                return false;
            };
            let in_z = z.contains(&w[1]);
            let arrows = from_pred == Endpoint::Arrow && from_succ == Endpoint::Arrow;
            let conflict = from_pred == Endpoint::Conflict || from_succ == Endpoint::Conflict;
            let may_collide = (from_pred == Endpoint::Arrow || unknown(from_pred))
                && (from_succ == Endpoint::Arrow || unknown(from_succ))
                && (arrows || conflict || self.has_edge(w[0], w[2]));
            (!arrows && !in_z)
                || (may_collide && (in_z || self.possible_descendant_in(w[1], z, memo)))
        })
    }

    /// True if some node of `z` is reachable from `v` along edges that no mark
    /// forbids reading as `a -> b` (no arrowhead at `a`, no tail at `b`).
    ///
    /// `memo` must be used with one fixed `z`.
    #[cfg(test)]
    fn possible_descendant_in(
        &self,
        v: DenseNodeId,
        z: &[DenseNodeId],
        memo: &mut DescendantMemo,
    ) -> bool {
        if memo.answer.len() != self.node_count() {
            memo.answer = vec![None; self.node_count()];
            memo.seen = vec![false; self.node_count()];
        }
        if let Some(known) = memo.answer[v.as_usize()] {
            return known;
        }
        let mut found = false;
        memo.touched.clear();
        memo.stack.clear();
        memo.stack.push(v);
        memo.seen[v.as_usize()] = true;
        memo.touched.push(v);
        'walk: while let Some(a) = memo.stack.pop() {
            for (b, at_a, at_b) in self.neighbors(a) {
                if at_a == Endpoint::Arrow || at_b == Endpoint::Tail || memo.seen[b.as_usize()] {
                    continue;
                }
                if z.contains(&b) {
                    found = true;
                    break 'walk;
                }
                memo.seen[b.as_usize()] = true;
                memo.touched.push(b);
                memo.stack.push(b);
            }
        }
        for &t in &memo.touched {
            memo.seen[t.as_usize()] = false;
        }
        memo.answer[v.as_usize()] = Some(found);
        found
    }

    /// Whether a definite-status path is active given `z` (m-connecting).
    ///
    /// A collider is open if it **or any definite directed descendant** is in `z`.
    ///
    /// # Errors
    ///
    /// [`GraphError::InvalidEndpoints`] when `path` is not a walk over existing edges of this
    /// graph (an unknown node, or two consecutive nodes that are not adjacent).
    pub fn path_active_given(
        &self,
        path: &[DenseNodeId],
        z: &[DenseNodeId],
    ) -> Result<bool, GraphError> {
        if path.windows(2).any(|w| self.edge_between(w[0], w[1]).is_none()) {
            return Err(GraphError::InvalidEndpoints {
                message: "path_active_given: consecutive path nodes must be adjacent",
            });
        }
        Ok(self.path_active_on_edges(path, z))
    }

    /// [`Self::path_active_given`] for a path already known to follow existing edges.
    pub(crate) fn path_active_on_edges(&self, path: &[DenseNodeId], z: &[DenseNodeId]) -> bool {
        if path.len() < 2 {
            return false;
        }
        let in_z = |n: DenseNodeId| z.contains(&n);
        if in_z(path[0]) || in_z(path[path.len() - 1]) {
            return true;
        }
        for i in 1..path.len() - 1 {
            let pred = path[i - 1];
            let v = path[i];
            let succ = path[i + 1];
            let (Some(e1), Some(e2)) = (self.edge_between(pred, v), self.edge_between(v, succ))
            else {
                return false;
            };
            let mark_from_pred = if e1.a == v { e1.at_a } else { e1.at_b };
            let mark_from_succ = if e2.a == v { e2.at_a } else { e2.at_b };
            let collider = matches!(mark_from_pred, Endpoint::Arrow)
                && matches!(mark_from_succ, Endpoint::Arrow);
            if collider {
                if !in_z(v) && !self.collider_descendant_in_z(v, z) {
                    return false;
                }
            } else if in_z(v) {
                return false;
            }
        }
        true
    }

    /// True if some node in `z` is a definite directed descendant of `v`.
    fn collider_descendant_in_z(&self, v: DenseNodeId, z: &[DenseNodeId]) -> bool {
        z.iter().any(|&d| d != v && self.reaches_directed(v, d))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pag_refuses_a_second_node_with_the_same_static_label() {
        let label = |raw: u32| NodeRef::Static(antecedent_core::VariableId::from_raw(raw));
        let mut g = Pag::empty();
        let first = g.add_node(label(7)).unwrap();
        assert!(matches!(g.add_node(label(7)), Err(GraphError::InvalidEndpoints { .. })));
        assert_eq!(g.node_count(), 1, "a refused node leaves no trace");
        let other = g.add_node(label(8)).unwrap();
        assert_eq!((first.raw(), other.raw()), (0, 1));
        // A copy claims independently of the graph it came from.
        let mut copy = g.clone();
        assert!(copy.add_node(label(7)).is_err());
        copy.add_node(label(9)).unwrap();
        g.add_node(label(9)).unwrap();
    }

    #[test]
    fn dead_end_partial_paths_consume_the_derived_visit_budget() {
        let mut graph = Pag::with_variables(9);
        for a in 0..8 {
            for b in a + 1..8 {
                graph
                    .insert_circle_circle(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b))
                    .unwrap();
            }
        }
        let x = DenseNodeId::from_raw(0);
        let y = DenseNodeId::from_raw(8);
        let paths = graph.definite_status_paths(x, y, 1, 9).unwrap();
        assert!(paths.paths.is_empty());
        assert!(paths.truncated);
        // The class-wide query no longer enumerates paths: `y` is unreachable.
        assert_eq!(
            graph.m_separation_status(x, y, &[], 1, 9).unwrap(),
            crate::msep::PagSeparation::Separated
        );

        let mut chain = Pag::with_variables(3);
        chain.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        chain.insert_directed(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
        let paths = chain
            .definite_status_paths(DenseNodeId::from_raw(0), DenseNodeId::from_raw(2), 1, 3)
            .unwrap();
        assert_eq!(paths.paths.len(), 1);
        assert!(!paths.truncated);
    }

    #[test]
    fn remove_edge_clears_both_halves() {
        let mut g = Pag::with_variables(2);
        let a = DenseNodeId::from_raw(0);
        let b = DenseNodeId::from_raw(1);
        g.insert_directed(a, b).unwrap();
        g.remove_edge(a, b).unwrap();
        assert!(!g.has_edge(a, b));
        assert!(g.remove_edge(a, b).is_err());
    }

    /// The stack search `walk_simple_paths` replaced, kept as an oracle.
    fn reference_walk(
        g: &Pag,
        x: DenseNodeId,
        y: DenseNodeId,
        max_len: usize,
    ) -> (Vec<Vec<DenseNodeId>>, bool) {
        let mut seen = Vec::new();
        let mut cut = false;
        let mut stack = vec![vec![x]];
        while let Some(path) = stack.pop() {
            let last = *path.last().unwrap();
            if path.len() > 1 && last == y {
                seen.push(path);
                continue;
            }
            let onward: Vec<_> =
                g.neighbors(last).map(|(n, _, _)| n).filter(|n| !path.contains(n)).collect();
            if path.len() >= max_len {
                cut |= !onward.is_empty();
                continue;
            }
            for n in onward {
                let mut next = path.clone();
                next.push(n);
                stack.push(next);
            }
        }
        (seen, cut)
    }

    #[test]
    fn simple_path_walk_matches_the_stack_search() {
        let mut state = 0xD1B5_4A32_D192_ED03_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..200 {
            let n = 2 + (next() % 6) as u32;
            let mut g = Pag::with_variables(n);
            for u in 0..n {
                for v in (u + 1)..n {
                    if next() % 100 < 45 {
                        let (a, b) = (DenseNodeId::from_raw(u), DenseNodeId::from_raw(v));
                        let _ = match next() % 3 {
                            0 => g.insert_directed(a, b),
                            1 => g.insert_circle_circle(a, b),
                            _ => g.insert_bidirected(a, b),
                        };
                    }
                }
            }
            for _ in 0..4 {
                let x = DenseNodeId::from_raw(u32::try_from(next() % u64::from(n)).unwrap());
                let y = DenseNodeId::from_raw(u32::try_from(next() % u64::from(n)).unwrap());
                let max_len = (next() % 8) as usize;
                let mut seen = Vec::new();
                let cut = g.walk_simple_paths(x, y, max_len, usize::MAX, |p| {
                    seen.push(p.to_vec());
                    true
                });
                assert_eq!(
                    (seen, cut),
                    reference_walk(&g, x, y, max_len),
                    "n={n} x={x:?} y={y:?} max_len={max_len}"
                );
            }
        }
    }

    #[test]
    fn class_member_cache_follows_mutation() {
        let n = DenseNodeId::from_raw;
        let mut g = Pag::with_variables(3);
        g.insert_circle_circle(n(0), n(1)).unwrap();
        let before = g.class_members();
        let ClassMembers::Cached(members) = before else { panic!("small class is cached") };
        let cloned = g.clone();
        g.insert_circle_circle(n(1), n(2)).unwrap();
        let ClassMembers::Cached(after) = g.class_members() else { panic!("cached") };
        assert_ne!(members.len(), after.len());
        let ClassMembers::Cached(still) = cloned.class_members() else { panic!("cached") };
        assert_eq!(members.len(), still.len());
        assert_eq!(g, g.clone());
    }

    #[test]
    fn a_directed_chain_is_a_definite_status_path_blocked_by_its_middle() {
        let mut g = Pag::with_variables(3);
        let a = DenseNodeId::from_raw(0);
        let b = DenseNodeId::from_raw(1);
        let c = DenseNodeId::from_raw(2);
        g.insert_directed(a, b).unwrap();
        g.insert_directed(b, c).unwrap();
        let paths = g.definite_status_paths(a, c, 10, 8).unwrap();
        assert!(!paths.paths.is_empty());
        assert!(g.path_active_given(&paths.paths[0].nodes, &[]).unwrap());
        assert!(!g.path_active_given(&paths.paths[0].nodes, &[b]).unwrap());
    }

    #[test]
    fn path_active_given_refuses_non_paths_and_unknown_nodes() {
        let mut g = Pag::with_variables(3);
        let a = DenseNodeId::from_raw(0);
        let b = DenseNodeId::from_raw(1);
        let c = DenseNodeId::from_raw(2);
        g.insert_directed(a, b).unwrap();
        g.insert_directed(b, c).unwrap();
        assert!(g.path_active_given(&[a, c], &[]).is_err());
        assert!(g.path_active_given(&[a, DenseNodeId::from_raw(99)], &[]).is_err());
    }

    #[test]
    fn neighbors_of_an_out_of_range_id_are_empty() {
        let g = Pag::with_variables(3);
        assert_eq!(g.neighbors(DenseNodeId::from_raw(99)).count(), 0);
    }

    /// Undoing the recorded mark changes, last first, restores the graph exactly, adjacency
    /// order included: through in-place updates, completed directed edges that move to the end
    /// of their lists, and a cycle rejection.
    #[test]
    fn undoable_marks_restore_the_graph_exactly() {
        let id = DenseNodeId::from_raw;
        let mut g = Pag::with_variables(4);
        for (a, b) in [(0, 1), (1, 2), (2, 0), (2, 3), (0, 3)] {
            g.insert_circle_circle(id(a), id(b)).unwrap();
        }
        let before = g.clone();
        let mut undo = Vec::new();
        let steps = [
            (0, 1, Endpoint::Tail, Endpoint::Arrow),
            (2, 3, Endpoint::Arrow, Endpoint::Arrow),
            (1, 2, Endpoint::Tail, Endpoint::Arrow),
            (0, 3, Endpoint::Circle, Endpoint::Arrow),
        ];
        for (a, b, at_a, at_b) in steps {
            g.set_marks_undoable(id(a), id(b), (at_a, at_b), &mut undo).unwrap();
        }
        // 2 -> 0 would close 0 -> 1 -> 2 -> 0: rejected, but recorded.
        assert!(
            g.set_marks_undoable(id(2), id(0), (Endpoint::Tail, Endpoint::Arrow), &mut undo)
                .is_err()
        );
        assert_eq!(undo.len(), steps.len() + 1);
        assert_ne!(g, before);
        while let Some(step) = undo.pop() {
            g.undo_marks(step);
        }
        assert_eq!(g, before);
        for i in 0..4 {
            let after: Vec<_> = g.neighbors(id(i)).collect();
            let original: Vec<_> = before.neighbors(id(i)).collect();
            assert_eq!(after, original, "node {i}");
        }
    }
}

/// Review artifact for a discovered static PAG (pending circle marks).
#[derive(Clone, Debug)]
pub struct PagReview {
    /// Proposed PAG.
    pub graph: Pag,
    /// Edges that still have at least one circle endpoint `(a,b)` with `a.raw() <= b.raw()`.
    pub pending_circles: Arc<[(DenseNodeId, DenseNodeId)]>,
    /// Algorithm id.
    pub algorithm: Arc<str>,
}

impl PagReview {
    /// Build review listing all circle-bearing edges.
    #[must_use]
    pub fn from_pag(graph: Pag, algorithm: impl Into<Arc<str>>) -> Self {
        let mut pending = Vec::new();
        for i in 0..graph.node_count() {
            let a = DenseNodeId::from_index(i);
            for (b, at_a, at_b) in graph.neighbors(a) {
                if b.raw() < a.raw() {
                    continue;
                }
                if matches!(at_a, Endpoint::Circle) || matches!(at_b, Endpoint::Circle) {
                    pending.push((a, b));
                }
            }
        }
        Self { graph, pending_circles: Arc::from(pending), algorithm: algorithm.into() }
    }

    /// Whether no circle marks remain.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.pending_circles.is_empty()
    }
}

#[cfg(test)]
mod review_tests {
    use super::*;

    #[test]
    fn a_review_is_complete_exactly_when_no_circle_edge_remains() {
        let mut with_circles = Pag::with_variables(2);
        with_circles
            .insert_circle_circle(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1))
            .unwrap();
        let mut directed_only = Pag::with_variables(2);
        directed_only.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        // (label, graph, pending circle edges)
        let cases = [("o-o edge", with_circles, 1), ("directed edge only", directed_only, 0)];
        for (label, graph, pending) in cases {
            let review = PagReview::from_pag(graph, "fci");
            assert_eq!(review.pending_circles.len(), pending, "{label}");
            assert_eq!(review.is_complete(), pending == 0, "{label}");
        }
    }
}
