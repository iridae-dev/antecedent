//! One directed graph shared by [`Dag`](crate::Dag), [`Admg`](crate::Admg), and
//! [`TemporalDag`](crate::TemporalDag).
//!
//! Those public types are wrappers: an ADMG adds bidirected edges, and a
//! temporal DAG adds lag rules. The node table and the directed edges live
//! here. Both are behind `Arc`, so a wrapper copy bumps refcounts until one
//! side adds a node or a directed edge. Equality compares the node table and the directed
//! edge set, never the insertion order of an adjacency row or the insertion scratch.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::HashSet;
use std::sync::Arc;

use antecedent_core::VariableId;

use crate::algo::{
    INSERTION_SORT_MAX, bfs_reaches, insert_sorted, kahn_order, kahn_order_polled, sort_insertion,
    sort_small,
};
use crate::error::GraphError;
use crate::types::{DenseNodeId, MarkedEdge, NodeRef};
use crate::workspace::GraphWorkspace;

/// The variables that label a `Static` node of a graph. A variable names at most one such node,
/// because a lookup of a node by its variable would otherwise alias two of them.
///
/// Every graph that stores `Static` labels claims them here when it adds a node, so the refusal
/// is one rule. The set is derived from the node table, so it never takes part in equality.
///
/// The set is two plain vectors rather than a tree or a hash table: a claim or lookup runs no
/// recursion, hashing or rebalancing, so a bounded model checker follows graph construction
/// exactly, and the set never depends on a hash seed.
#[derive(Clone, Debug, Default)]
pub(crate) struct StaticLabels(Option<Arc<ClaimedLabels>>);

/// Claimed variables: an ascending run plus the variables claimed since the last merge.
///
/// A claim is inserted into the ascending `recent`; `recent` is merged into `sorted` once it holds at
/// least [`Self::MERGE_AT`] variables and at least the square root of `sorted.len()`. A lookup is
/// a binary search of each run. `n` claims in ascending order cost `O(n log n)`
/// (every merge appends); in the worst order the merges move `O(n^1.5)` elements.
#[derive(Clone, Debug, Default)]
struct ClaimedLabels {
    /// Merged variables, strictly ascending.
    sorted: Vec<VariableId>,
    /// Variables claimed since the last merge, strictly ascending.
    recent: Vec<VariableId>,
}

impl ClaimedLabels {
    /// Smallest `recent` run that is merged.
    const MERGE_AT: usize = 32;

    fn contains(&self, variable: VariableId) -> bool {
        self.recent.binary_search(&variable).is_ok() || self.sorted.binary_search(&variable).is_ok()
    }

    /// Record a variable that is not yet claimed.
    fn insert(&mut self, variable: VariableId) {
        insert_sorted(&mut self.recent, variable);
        let run = self.recent.len();
        if run >= Self::MERGE_AT && run.saturating_mul(run) >= self.sorted.len() {
            self.merge();
        }
    }

    /// Merge the ascending `recent` into `sorted`.
    fn merge(&mut self) {
        let mut recent = core::mem::take(&mut self.recent);
        match (self.sorted.last(), recent.first()) {
            (Some(&last), Some(&first)) if last > first => {
                let mut merged = Vec::with_capacity(self.sorted.len() + recent.len());
                let (mut left, mut right) = (0, 0);
                while left < self.sorted.len() && right < recent.len() {
                    if self.sorted[left] < recent[right] {
                        merged.push(self.sorted[left]);
                        left += 1;
                    } else {
                        merged.push(recent[right]);
                        right += 1;
                    }
                }
                merged.extend_from_slice(&self.sorted[left..]);
                merged.extend_from_slice(&recent[right..]);
                self.sorted = merged;
            }
            _ => self.sorted.extend_from_slice(&recent),
        }
        recent.clear();
        self.recent = recent;
    }
}

impl StaticLabels {
    /// No labels claimed; usable in `const` constructors.
    pub(crate) const fn new() -> Self {
        Self(None)
    }

    /// Record `node`'s variable when it is a `Static` label; other kinds carry no variable label.
    ///
    /// # Errors
    ///
    /// [`GraphError::InvalidEndpoints`] when an earlier node already carries the label.
    pub(crate) fn claim(&mut self, node: NodeRef) -> Result<(), GraphError> {
        let NodeRef::Static(variable) = node else {
            return Ok(());
        };
        if self.0.as_ref().is_some_and(|claimed| claimed.contains(variable)) {
            return Err(GraphError::InvalidEndpoints {
                message: "a variable labels at most one static node",
            });
        }
        Arc::make_mut(self.0.get_or_insert_with(Default::default)).insert(variable);
        Ok(())
    }

    /// Claim every static label in `nodes` as one ascending run.
    ///
    /// The set is what [`Self::claim`] records for these nodes one at a time, including the
    /// refusal of a repeated static variable. Non-static nodes carry no variable label. The run
    /// is stored in `sorted` and `recent` stays empty, so this path never calls
    /// [`ClaimedLabels::merge`].
    ///
    /// That merge allocates `sorted.len() + recent.len()`. A bounded checker does not keep those
    /// lengths concrete once vector growth has a symbolic capacity, so it enters the merge and
    /// the allocation-failure path before it can emit a verification condition. A monomorphized
    /// `N` of at most [`crate::algo::INSERTION_SORT_MAX`] (the identity harnesses use three)
    /// insertion-sorts one buffer of capacity `N` and never builds that sum.
    pub(crate) fn claim_sorted<const N: usize>(
        &mut self,
        nodes: &[NodeRef; N],
    ) -> Result<(), GraphError> {
        let sorted = sorted_static_labels(nodes)?;
        if sorted.is_empty() {
            return Ok(());
        }
        self.0 = Some(Arc::new(ClaimedLabels { sorted, recent: Vec::new() }));
        Ok(())
    }
}

/// Static labels of `nodes`, strictly ascending.
///
/// `N <= INSERTION_SORT_MAX` and the larger case are separate functions, so a monomorphization
/// for three nodes contains the insertion sort only.
fn sorted_static_labels<const N: usize>(
    nodes: &[NodeRef; N],
) -> Result<Vec<VariableId>, GraphError> {
    if N <= INSERTION_SORT_MAX {
        sorted_static_labels_insertion(nodes)
    } else {
        sorted_static_labels_large(nodes)
    }
}

fn sorted_static_labels_insertion<const N: usize>(
    nodes: &[NodeRef; N],
) -> Result<Vec<VariableId>, GraphError> {
    // Capacity is the const node count, so pushes do not grow the buffer and the sort does
    // not allocate. `ClaimedLabels::merge` is not called.
    let mut sorted = Vec::with_capacity(N);
    for node in nodes {
        if let NodeRef::Static(variable) = *node {
            sorted.push(variable);
        }
    }
    sort_insertion(&mut sorted);
    reject_repeated_labels(&sorted)?;
    Ok(sorted)
}

fn sorted_static_labels_large<const N: usize>(
    nodes: &[NodeRef; N],
) -> Result<Vec<VariableId>, GraphError> {
    let mut sorted = Vec::with_capacity(N);
    for node in nodes {
        if let NodeRef::Static(variable) = *node {
            sorted.push(variable);
        }
    }
    sort_small(&mut sorted);
    reject_repeated_labels(&sorted)?;
    Ok(sorted)
}

fn reject_repeated_labels(sorted: &[VariableId]) -> Result<(), GraphError> {
    for index in 1..sorted.len() {
        if sorted[index] == sorted[index - 1] {
            return Err(GraphError::InvalidEndpoints {
                message: "a variable labels at most one static node",
            });
        }
    }
    Ok(())
}

impl PartialEq for StaticLabels {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Eq for StaticLabels {}

/// Node labels plus outgoing and incoming directed adjacency.
///
/// [`Dag`](crate::Dag), [`Admg`](crate::Admg), and [`TemporalDag`](crate::TemporalDag)
/// each own one of these and add only the checks that belong to that type.
#[derive(Clone)]
pub(crate) struct DirectedCore {
    nodes: Arc<Vec<NodeRef>>,
    /// Variables labelling a `Static` node: a variable names at most one node, so a lookup by
    /// variable never aliases two nodes.
    static_labels: StaticLabels,
    children: Arc<Vec<Vec<DenseNodeId>>>,
    parents: Arc<Vec<Vec<DenseNodeId>>>,
    /// Every directed edge, keyed `(parent, child)`, once the graph has more than
    /// [`EDGE_INDEX_FROM_NODES`] nodes: the duplicate check is then one lookup rather than a scan
    /// of an insertion-ordered row. A smaller graph scans the shorter of the parent's child row
    /// and the child's parent row (fewer than [`EDGE_INDEX_FROM_NODES`] entries), so building it
    /// hashes nothing.
    edge_index: Option<Arc<HashSet<(DenseNodeId, DenseNodeId)>>>,
    insert_ws: GraphWorkspace,
}

/// Node count above which [`DirectedCore`] keeps a hashed edge index.
const EDGE_INDEX_FROM_NODES: usize = 64;

/// The edge index is derived from the adjacency rows and its hash order is not stable between
/// two graphs with the same edges, so the rendering leaves it out: equal graphs render alike.
impl std::fmt::Debug for DirectedCore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DirectedCore")
            .field("nodes", &self.nodes)
            .field("children", &self.children)
            .field("parents", &self.parents)
            .field("insert_ws", &self.insert_ws)
            .finish_non_exhaustive()
    }
}

impl Default for DirectedCore {
    fn default() -> Self {
        Self::new()
    }
}

impl DirectedCore {
    /// Empty node table and adjacency.
    pub(crate) fn new() -> Self {
        Self {
            nodes: Arc::new(Vec::new()),
            static_labels: StaticLabels::new(),
            children: Arc::new(Vec::new()),
            parents: Arc::new(Vec::new()),
            edge_index: None,
            insert_ws: GraphWorkspace::default(),
        }
    }

    /// Node table in `nodes`' order, static labels claimed as one sorted run.
    ///
    /// See [`StaticLabels::claim_sorted`]. The duplicate-edge index is left unset: it is built
    /// only when [`Self::push_node`] passes [`EDGE_INDEX_FROM_NODES`], and a graph with no edges
    /// yet checks duplicates by scanning the rows. The identity harnesses pass three nodes, so
    /// this constructor does not hash.
    ///
    /// # Errors
    ///
    /// [`GraphError::TooManyNodes`] when `N` does not fit in `u32`, and
    /// [`GraphError::InvalidEndpoints`] when a static variable is repeated.
    pub(crate) fn from_nodes<const N: usize>(nodes: &[NodeRef; N]) -> Result<Self, GraphError> {
        if u32::try_from(N).is_err() {
            return Err(GraphError::TooManyNodes);
        }
        let mut static_labels = StaticLabels::new();
        static_labels.claim_sorted(nodes)?;
        Ok(Self {
            nodes: Arc::new(nodes.to_vec()),
            static_labels,
            children: Arc::new(vec![Vec::<DenseNodeId>::new(); N]),
            parents: Arc::new(vec![Vec::<DenseNodeId>::new(); N]),
            // Scanning rows, not a hashed index. See the function docs.
            edge_index: None,
            insert_ws: GraphWorkspace::default(),
        })
    }

    /// Node labels in dense order.
    pub(crate) fn nodes(&self) -> &[NodeRef] {
        &self.nodes
    }

    /// Shared node labels. A copy shares the allocation until one side adds a node.
    #[cfg(test)]
    pub(crate) fn shared_nodes(&self) -> Arc<Vec<NodeRef>> {
        Arc::clone(&self.nodes)
    }

    /// Node count.
    pub(crate) fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Whether the node table is empty.
    pub(crate) fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Append `node` and one empty adjacency row.
    ///
    /// # Errors
    ///
    /// [`GraphError::TooManyNodes`] when the dense id would not fit in `u32`, and
    /// [`GraphError::InvalidEndpoints`] when `node` is a `Static` label an earlier node carries.
    pub(crate) fn push_labeled(&mut self, node: NodeRef) -> Result<DenseNodeId, GraphError> {
        let id = u32::try_from(self.nodes.len()).map_err(|_| GraphError::TooManyNodes)?;
        self.static_labels.claim(node)?;
        Arc::make_mut(&mut self.nodes).push(node);
        self.push_node();
        Ok(DenseNodeId::from_raw(id))
    }

    /// One empty adjacency row. Called once per added node. The node that takes the graph past
    /// [`EDGE_INDEX_FROM_NODES`] nodes builds the edge index from the rows.
    pub(crate) fn push_node(&mut self) {
        Arc::make_mut(&mut self.children).push(Vec::new());
        Arc::make_mut(&mut self.parents).push(Vec::new());
        if self.edge_index.is_none() && self.children.len() > EDGE_INDEX_FROM_NODES {
            let index: HashSet<(DenseNodeId, DenseNodeId)> = self
                .children
                .iter()
                .enumerate()
                .flat_map(|(i, kids)| {
                    let from = DenseNodeId::from_index(i);
                    kids.iter().map(move |&to| (from, to))
                })
                .collect();
            self.edge_index = Some(Arc::new(index));
        }
    }

    /// Outgoing lists, node order.
    pub(crate) fn child_adj(&self) -> &[Vec<DenseNodeId>] {
        &self.children
    }

    /// Incoming lists, node order.
    pub(crate) fn parent_adj(&self) -> &[Vec<DenseNodeId>] {
        &self.parents
    }

    /// Children of `id`, or empty when `id` is outside the graph.
    pub(crate) fn children_of(&self, id: DenseNodeId) -> &[DenseNodeId] {
        self.children.get(id.as_usize()).map_or(&[], Vec::as_slice)
    }

    /// Parents of `id`, or empty when `id` is outside the graph.
    pub(crate) fn parents_of(&self, id: DenseNodeId) -> &[DenseNodeId] {
        self.parents.get(id.as_usize()).map_or(&[], Vec::as_slice)
    }

    /// Whether `from` reaches `to`, including the case `from == to`.
    ///
    /// An unknown node reaches only itself. [`Admg`](crate::Admg) and
    /// [`TemporalDag`](crate::TemporalDag) both use this predicate.
    pub(crate) fn reaches(&self, from: DenseNodeId, to: DenseNodeId) -> bool {
        let mut ws = GraphWorkspace::default();
        self.reaches_with(from, to, &mut ws)
    }

    /// Directed edges as marked edges, parent then child, in node order.
    pub(crate) fn marked_edges(&self) -> impl Iterator<Item = MarkedEdge> + '_ {
        self.children.iter().enumerate().flat_map(|(i, kids)| {
            let from = DenseNodeId::from_index(i);
            kids.iter().copied().map(move |to| MarkedEdge::directed(from, to))
        })
    }

    /// Directed edges as raw `(parent, child)` dense-id pairs in ascending order.
    pub(crate) fn edge_pairs_sorted(&self) -> Vec<(u32, u32)> {
        sorted_row_pairs(&self.children, |_, _| true)
    }

    /// Whether `from -> to` is already present.
    pub(crate) fn has_edge(&self, from: DenseNodeId, to: DenseNodeId) -> bool {
        if let Some(index) = &self.edge_index {
            return index.contains(&(from, to));
        }
        let (kids, parents) = (self.children_of(from), self.parents_of(to));
        if kids.len() <= parents.len() { kids.contains(&to) } else { parents.contains(&from) }
    }

    /// Directed edge count.
    fn edge_count(&self) -> usize {
        self.children.iter().map(Vec::len).sum()
    }

    /// Reachability using a reusable workspace.
    pub(crate) fn reaches_with(
        &self,
        from: DenseNodeId,
        to: DenseNodeId,
        ws: &mut GraphWorkspace,
    ) -> bool {
        bfs_reaches(&self.children, from, to, ws)
    }

    /// Kahn order by smallest label, or `None` when the directed edges contain a cycle.
    pub(crate) fn topological_order(&self) -> Option<Vec<DenseNodeId>> {
        kahn_order(&self.parents, &self.children, &self.nodes)
    }

    /// [`Self::topological_order`] polling `poll` at every node and edge it visits.
    pub(crate) fn topological_order_polled<E>(
        &self,
        poll: impl FnMut() -> Result<(), E>,
    ) -> Result<Option<Vec<DenseNodeId>>, E> {
        kahn_order_polled(&self.parents, &self.children, &self.nodes, poll)
    }

    /// Duplicate, then a cycle through `to` back to `from`, then the edge.
    ///
    /// The caller has already checked that both endpoints exist and that any
    /// graph-specific rule (self-loop, temporal order) accepts the edge.
    pub(crate) fn try_insert(
        &mut self,
        from: DenseNodeId,
        to: DenseNodeId,
    ) -> Result<(), GraphError> {
        if self.has_edge(from, to) {
            return Err(GraphError::DuplicateEdge { from: from.raw(), to: to.raw() });
        }
        let mut ws = core::mem::take(&mut self.insert_ws);
        let cycle = bfs_reaches(&self.children, to, from, &mut ws);
        self.insert_ws = ws;
        if cycle {
            return Err(GraphError::Cycle { from: from.raw(), to: to.raw() });
        }
        self.push_unchecked(from, to);
        Ok(())
    }

    /// Cancellation-aware cycle check for an admitted temporal unrolling.
    pub(crate) fn try_insert_temporal(
        &mut self,
        from: DenseNodeId,
        to: DenseNodeId,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<(), GraphError> {
        use antecedent_core::TemporalMaterializationError;
        if ctx.cancellation.is_cancelled() {
            return Err(TemporalMaterializationError::Cancelled.into());
        }
        if self.has_edge(from, to) {
            return Err(GraphError::DuplicateEdge { from: from.raw(), to: to.raw() });
        }
        let mut ws = core::mem::take(&mut self.insert_ws);
        ws.prepare(self.children.len());
        ws.frontier.push(to);
        ws.visited.insert(to);
        let mut cycle = false;
        while let Some(node) = ws.frontier.pop() {
            if ctx.cancellation.is_cancelled() {
                self.insert_ws = ws;
                return Err(TemporalMaterializationError::Cancelled.into());
            }
            for &child in &self.children[node.as_usize()] {
                if ctx.cancellation.is_cancelled() {
                    self.insert_ws = ws;
                    return Err(TemporalMaterializationError::Cancelled.into());
                }
                if child == from {
                    cycle = true;
                    break;
                }
                if !ws.visited.contains(child) {
                    ws.visited.insert(child);
                    ws.frontier.push(child);
                }
            }
            if cycle {
                break;
            }
        }
        self.insert_ws = ws;
        if cycle {
            return Err(GraphError::Cycle { from: from.raw(), to: to.raw() });
        }
        self.push_unchecked(from, to);
        Ok(())
    }

    /// Append an edge. The caller guarantees both nodes exist, the edge is new,
    /// and the directed graph stays acyclic.
    pub(crate) fn push_unchecked(&mut self, from: DenseNodeId, to: DenseNodeId) {
        Arc::make_mut(&mut self.children)[from.as_usize()].push(to);
        Arc::make_mut(&mut self.parents)[to.as_usize()].push(from);
        if let Some(index) = &mut self.edge_index {
            Arc::make_mut(index).insert((from, to));
        }
    }

    /// Append `from -> to` when it is not already present. Does not search for a cycle.
    pub(crate) fn push_if_absent(&mut self, from: DenseNodeId, to: DenseNodeId) -> bool {
        if self.has_edge(from, to) {
            return false;
        }
        self.push_unchecked(from, to);
        true
    }

    /// Directed edge-set equality: the same `(parent, child)` pairs, whatever order the edges
    /// were inserted in. Neither the row order nor the insertion scratch is part of the graph.
    pub(crate) fn same_edges(&self, other: &Self) -> bool {
        // Each parent row is determined by the children, so the child rows decide.
        if Arc::ptr_eq(&self.children, &other.children) {
            return true;
        }
        // The edge index holds exactly the pairs in the adjacency rows, so set equality of the
        // index is edge-set equality.
        if let (Some(mine), Some(theirs)) = (&self.edge_index, &other.edge_index) {
            return Arc::ptr_eq(mine, theirs) || mine == theirs;
        }
        // A graph holds each edge once, so equal counts plus inclusion is set equality.
        self.edge_count() == other.edge_count()
            && self.children.iter().enumerate().all(|(i, kids)| {
                let from = DenseNodeId::from_index(i);
                kids.iter().all(|&to| other.has_edge(from, to))
            })
    }

    /// Node-table and edge-list equality. The insertion scratch is not part of the graph.
    pub(crate) fn same_directed(&self, other: &Self) -> bool {
        self.nodes.as_slice() == other.nodes.as_slice() && self.same_edges(other)
    }

    /// Whether appending `edges` in order adds only new edges and stays acyclic.
    ///
    /// Endpoints outside the graph are rejected here so the caller can fall
    /// back to [`Self::try_insert`], which is what reports [`GraphError::UnknownNode`].
    /// A self-loop fails the acyclicity check, matching one-edge insertion on a DAG.
    pub(crate) fn accepts_new_edges(&self, edges: &[(DenseNodeId, DenseNodeId)]) -> bool {
        edges.is_empty() || self.with_checked_new_edges(edges).is_some()
    }

    /// The updated core after a single cycle check, when all edges are new and legal.
    pub(crate) fn with_checked_new_edges(
        &self,
        edges: &[(DenseNodeId, DenseNodeId)],
    ) -> Option<Self> {
        let n = self.children.len();
        let mut seen = std::collections::HashSet::with_capacity(edges.len());
        for &(from, to) in edges {
            if from.as_usize() >= n || to.as_usize() >= n {
                return None;
            }
            if !seen.insert((from, to)) || self.has_edge(from, to) {
                return None;
            }
        }
        let mut trial = self.clone();
        if edges.is_empty() {
            return Some(trial);
        }
        trial.push_edges(edges);
        crate::algo::is_dag(trial.parent_adj(), trial.child_adj()).then_some(trial)
    }

    /// Append edges. The caller has already accepted them with [`Self::accepts_new_edges`]
    /// or an equivalent per-edge check.
    pub(crate) fn push_edges(&mut self, edges: &[(DenseNodeId, DenseNodeId)]) {
        for &(from, to) in edges {
            self.push_unchecked(from, to);
        }
    }
}

/// Sorted directed adjacency that may contain cycles.
///
/// [`DirectedCore`] appends and rejects a cycle. This store keeps each child
/// list and each parent list in ascending dense-id order and does not search
/// for a cycle. [`Self::known`] and [`crate::algo::insert_sorted`] are the one copy
/// of those operations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DirectedStore {
    nodes: Vec<NodeRef>,
    static_labels: StaticLabels,
    children: Vec<Vec<DenseNodeId>>,
    parents: Vec<Vec<DenseNodeId>>,
}

impl DirectedStore {
    /// Empty node table and adjacency.
    pub(crate) const fn empty() -> Self {
        Self {
            nodes: Vec::new(),
            static_labels: StaticLabels::new(),
            children: Vec::new(),
            parents: Vec::new(),
        }
    }

    /// Node labels in dense order.
    pub(crate) fn nodes(&self) -> &[NodeRef] {
        &self.nodes
    }

    /// Node count.
    pub(crate) fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Whether the node table is empty.
    pub(crate) fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Outgoing lists, node order.
    pub(crate) fn child_rows(&self) -> &[Vec<DenseNodeId>] {
        &self.children
    }

    /// Incoming lists, node order.
    pub(crate) fn parent_rows(&self) -> &[Vec<DenseNodeId>] {
        &self.parents
    }

    /// Children of `id`, or empty when `id` is outside the graph.
    pub(crate) fn children_of(&self, id: DenseNodeId) -> &[DenseNodeId] {
        self.children.get(id.as_usize()).map_or(&[], Vec::as_slice)
    }

    /// Parents of `id`, or empty when `id` is outside the graph.
    pub(crate) fn parents_of(&self, id: DenseNodeId) -> &[DenseNodeId] {
        self.parents.get(id.as_usize()).map_or(&[], Vec::as_slice)
    }

    /// Whether `id` indexes a graph of `node_count` nodes.
    pub(crate) fn known(node_count: usize, id: DenseNodeId) -> Result<(), GraphError> {
        if id.as_usize() >= node_count {
            Err(GraphError::UnknownNode { id: id.raw() })
        } else {
            Ok(())
        }
    }

    /// Append `node` and one empty adjacency row.
    ///
    /// # Errors
    ///
    /// [`GraphError::TooManyNodes`] when the dense id would not fit in `u32`, and
    /// [`GraphError::InvalidEndpoints`] when `node` is a `Static` label an earlier node carries.
    pub(crate) fn push_labeled(&mut self, node: NodeRef) -> Result<DenseNodeId, GraphError> {
        let id = u32::try_from(self.nodes.len()).map_err(|_| GraphError::TooManyNodes)?;
        self.static_labels.claim(node)?;
        self.nodes.push(node);
        self.children.push(Vec::new());
        self.parents.push(Vec::new());
        Ok(DenseNodeId::from_raw(id))
    }

    /// Record `from -> to` in both adjacency lists.
    ///
    /// The caller has checked that both nodes exist and that the edge is not a
    /// self-loop. A duplicate is not inserted.
    ///
    /// # Errors
    ///
    /// [`GraphError::DuplicateEdge`] when the directed edge is already present.
    pub(crate) fn link(&mut self, from: DenseNodeId, to: DenseNodeId) -> Result<(), GraphError> {
        if !insert_sorted(&mut self.children[from.as_usize()], to) {
            return Err(GraphError::DuplicateEdge { from: from.raw(), to: to.raw() });
        }
        if !insert_sorted(&mut self.parents[to.as_usize()], from) {
            let kids = &mut self.children[from.as_usize()];
            let at = kids.binary_search(&to).expect("child edge was just inserted");
            kids.remove(at);
            return Err(GraphError::DuplicateEdge { from: from.raw(), to: to.raw() });
        }
        Ok(())
    }

    /// Directed edges as raw `(parent, child)` pairs in ascending order.
    pub(crate) fn edge_pairs_sorted(&self) -> Vec<(u32, u32)> {
        sorted_row_pairs(&self.children, |_, _| true)
    }
}

/// Whether two adjacency tables hold the same neighbors per node, ignoring the order inside
/// each row. Equal rows are accepted without sorting; only differing rows are compared sorted.
pub(crate) fn same_rows_as_sets(a: &[Vec<DenseNodeId>], b: &[Vec<DenseNodeId>]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            x == y
                || (x.len() == y.len() && {
                    let (mut x, mut y) = (x.clone(), y.clone());
                    x.sort_unstable();
                    y.sort_unstable();
                    x == y
                })
        })
}

/// `(row index, entry)` pairs of adjacency `rows` that `keep` accepts, ascending.
///
/// The one mechanism behind every sorted edge-pair listing: directed edges keep every pair,
/// a symmetric bidirected row keeps each unordered pair once with `to > from`.
pub(crate) fn sorted_row_pairs(
    rows: &[Vec<DenseNodeId>],
    mut keep: impl FnMut(u32, u32) -> bool,
) -> Vec<(u32, u32)> {
    let mut pairs = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        let from = u32::try_from(i).expect("node fit");
        pairs.extend(row.iter().map(|to| (from, to.raw())).filter(|&(f, t)| keep(f, t)));
    }
    pairs.sort_unstable();
    pairs
}

#[cfg(test)]
mod label_and_edge_index_tests {
    use antecedent_core::VariableId;

    use crate::error::GraphError;
    use crate::types::{DenseNodeId, NodeRef};
    use crate::{Admg, Dag};

    /// A permutation of `0..count`, scrambled by a multiplier coprime to `count`.
    fn scrambled(count: u32, multiplier: u32) -> impl Iterator<Item = u32> {
        (0..count).map(move |index| (index * multiplier + 7) % count)
    }

    fn node(variable: u32) -> NodeRef {
        NodeRef::Static(VariableId::from_raw(variable))
    }

    /// Claims in ascending, descending and scrambled order, across many merges of the recent
    /// run, refuse every repeated variable and accept every new one.
    #[test]
    fn static_labels_refuse_repeats_in_every_claim_order() {
        let count = 5000_u32;
        let orders: [Vec<u32>; 3] =
            [(0..count).collect(), (0..count).rev().collect(), scrambled(count, 2_741).collect()];
        for order in orders {
            let mut dag = Dag::empty();
            for (claimed, &raw) in order.iter().enumerate() {
                // Sparse variables, so a dense lookup by raw id could not stand in for the set.
                dag.add_node(node(raw * 3)).unwrap();
                if claimed % 97 == 0 {
                    for &earlier in &order[..=claimed] {
                        assert!(matches!(
                            dag.add_node(node(earlier * 3)),
                            Err(GraphError::InvalidEndpoints { .. })
                        ));
                    }
                }
            }
            for &raw in &order {
                assert!(dag.add_node(node(raw * 3)).is_err());
                assert!(dag.add_node(node(raw * 3 + 1)).is_ok());
            }
        }
    }

    /// The duplicate check and graph equality agree before and after the edge index is built
    /// (the 65th node), including edges inserted before the index existed.
    #[test]
    fn edge_checks_agree_across_the_edge_index_threshold() {
        let id = DenseNodeId::from_raw;
        for nodes in [3_u32, 64, 65, 200] {
            let edges: Vec<(u32, u32)> = (0..nodes)
                .flat_map(|from| (from + 1..nodes).map(move |to| (from, to)))
                .filter(|&(from, to)| (from * 31 + to * 17) % 5 < 2)
                .collect();
            // Edges inserted while the graph grows: each edge goes in once both ends exist.
            let mut growing = Dag::empty();
            let mut next = 0;
            for added in 0..nodes {
                growing.add_node(node(added)).unwrap();
                while next < edges.len() && edges[next].1 <= added {
                    let (from, to) = edges[next];
                    growing.insert_directed(id(from), id(to)).unwrap();
                    next += 1;
                }
            }
            // The same edges inserted in reverse into a graph built at full size.
            let mut built = Dag::with_variables(nodes);
            for &(from, to) in edges.iter().rev() {
                built.insert_directed(id(from), id(to)).unwrap();
            }
            assert_eq!(growing, built);
            for &(from, to) in &edges {
                for graph in [&mut growing, &mut built] {
                    assert!(matches!(
                        graph.insert_directed(id(from), id(to)),
                        Err(GraphError::DuplicateEdge { .. })
                    ));
                }
            }
            let mut admg = Admg::with_variables(nodes);
            for &(from, to) in &edges {
                admg.insert_directed(id(from), id(to)).unwrap();
            }
            assert!(admg.insert_directed(id(edges[0].0), id(edges[0].1)).is_err());
            // One edge fewer is a different graph.
            let mut fewer = Dag::with_variables(nodes);
            for &(from, to) in &edges[1..] {
                fewer.insert_directed(id(from), id(to)).unwrap();
            }
            assert_ne!(fewer, built);
            fewer.insert_directed(id(edges[0].0), id(edges[0].1)).unwrap();
            assert_eq!(fewer, built);
        }
    }
}
