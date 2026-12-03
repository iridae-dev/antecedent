//! Static CPDAG and temporal CPDAG.
//!
//! Undirected marks use [`Endpoint::Tail`](crate::Endpoint::Tail)–tail.
//! Orientation conflicts use [`Endpoint::Conflict`](crate::Endpoint::Conflict)–conflict (`x-x`).
//! [`Endpoint::Circle`](crate::Endpoint::Circle) is rejected (reserved for PAG/LPCMCI).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::{Lag, TemporalNodeKey, VariableId};

use crate::dag::Dag;
use crate::directed::StaticLabels;
use crate::error::GraphError;
use crate::marked_storage::{self, AdjEntry};
use crate::temporal::TemporalDag;
use crate::types::{DenseNodeId, Endpoint, MarkedEdge, NodeRef};
use crate::workspace::GraphWorkspace;

/// Static CPDAG over variables .
///
/// Distinct from [`TemporalCpdag`]: accepts only [`NodeRef::Static`].
///
/// The node and adjacency storage is shared copy-on-write, so cloning a CPDAG (to keep one as
/// evidence beside the review built from it) copies nothing until one of the two is edited.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cpdag {
    nodes: Arc<Vec<NodeRef>>,
    static_labels: StaticLabels,
    adj: Arc<Vec<Vec<AdjEntry>>>,
}

impl Cpdag {
    crate::marked_storage::impl_cpdag_accessors!();

    /// Empty static CPDAG.
    #[must_use]
    pub fn empty() -> Self {
        Self { nodes: Arc::default(), static_labels: StaticLabels::default(), adj: Arc::default() }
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

    /// Schema-aligned CPDAG with named directed edges (`VariableId` raw == dense id).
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

    /// Add a static node.
    ///
    /// # Errors
    ///
    /// Non-static refs, a `Static` label an earlier node carries, or capacity overflow.
    pub fn add_node(&mut self, node: NodeRef) -> Result<DenseNodeId, GraphError> {
        if !node.is_static_graph_node() {
            return Err(GraphError::InvalidEndpoints {
                message: "Cpdag accepts only Static or Unfolded nodes",
            });
        }
        let id = u32::try_from(self.nodes.len()).map_err(|_| GraphError::TooManyNodes)?;
        self.static_labels.claim(node)?;
        Arc::make_mut(&mut self.nodes).push(node);
        Arc::make_mut(&mut self.adj).push(Vec::new());
        Ok(DenseNodeId::from_raw(id))
    }

    /// Insert a CPDAG-legal marked edge (directed or undirected).
    ///
    /// # Errors
    ///
    /// Unknown nodes, duplicates, illegal marks, self-loops, or directed cycles.
    pub fn insert_marked(&mut self, edge: MarkedEdge) -> Result<(), GraphError> {
        if !edge.is_cpdag_legal() {
            return Err(GraphError::InvalidEndpoints {
                message: "CPDAG accepts only Tail–Arrow, Tail–Tail, or Conflict–Conflict marks",
            });
        }
        self.validate_node(edge.a)?;
        self.validate_node(edge.b)?;
        if edge.a == edge.b {
            return Err(GraphError::Cycle { from: edge.a.raw(), to: edge.b.raw() });
        }
        marked_storage::insert_marked_finish(Arc::make_mut(&mut self.adj).as_mut_slice(), edge)
    }

    /// Insert directed edge `from -> to`.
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

    /// Insert undirected edge `a — b`.
    ///
    /// # Errors
    ///
    /// See [`Self::insert_marked`].
    pub fn insert_undirected(&mut self, a: DenseNodeId, b: DenseNodeId) -> Result<(), GraphError> {
        self.insert_marked(MarkedEdge::undirected(a, b))
    }

    /// Remove any edge between `a` and `b`.
    ///
    /// # Errors
    ///
    /// Unknown nodes.
    pub fn remove_edge(&mut self, a: DenseNodeId, b: DenseNodeId) -> Result<(), GraphError> {
        self.validate_node(a)?;
        self.validate_node(b)?;
        marked_storage::remove_edge(Arc::make_mut(&mut self.adj).as_mut_slice(), a, b);
        Ok(())
    }

    /// Orient an existing undirected edge as `from -> to`.
    ///
    /// # Errors
    ///
    /// Missing edge, already directed, cycle, or unknown nodes.
    pub fn orient_undirected(
        &mut self,
        from: DenseNodeId,
        to: DenseNodeId,
    ) -> Result<(), GraphError> {
        self.validate_node(from)?;
        self.validate_node(to)?;
        marked_storage::orient_undirected_finish(
            Arc::make_mut(&mut self.adj).as_mut_slice(),
            from,
            to,
        )
    }

    /// Undo [`Self::orient_undirected`]: return the edge `from -> to` it oriented to `Tail–Tail`
    /// in place, so the adjacency lists are what they were before the orientation.
    pub(crate) fn restore_undirected(
        &mut self,
        from: DenseNodeId,
        to: DenseNodeId,
    ) -> Result<(), GraphError> {
        marked_storage::set_marks(
            Arc::make_mut(&mut self.adj).as_mut_slice(),
            from,
            to,
            Endpoint::Tail,
            Endpoint::Tail,
        )
    }

    /// Mark an existing edge as an `x-x` conflict.
    ///
    /// # Errors
    ///
    /// Missing edge or unknown nodes.
    pub fn mark_conflict(&mut self, a: DenseNodeId, b: DenseNodeId) -> Result<(), GraphError> {
        self.validate_node(a)?;
        self.validate_node(b)?;
        marked_storage::mark_conflict_finish(Arc::make_mut(&mut self.adj).as_mut_slice(), a, b)
    }

    /// All adjacency neighbors (any mark).
    #[must_use]
    pub fn adjacent(&self, id: DenseNodeId) -> Vec<DenseNodeId> {
        if id.as_usize() >= self.node_count() {
            return Vec::new();
        }
        self.adj[id.as_usize()].iter().map(|e| e.neighbor).collect()
    }

    /// Build from a directed [`Dag`].
    #[must_use]
    pub fn from_dag(dag: &Dag) -> Self {
        let mut g = Self::empty();
        for node in dag.nodes() {
            let _ = g.add_node(*node);
        }
        for e in dag.edges() {
            if let Some((from, to)) = e.parent_child() {
                let _ = g.insert_directed(from, to);
            }
        }
        g
    }

    /// Extract a directed [`Dag`] from directed edges only (drops undirected).
    ///
    /// # Errors
    ///
    /// Propagates insert failures.
    pub fn to_directed_skeleton(&self) -> Result<Dag, GraphError> {
        let mut dag = Dag::empty();
        for node in self.nodes.iter() {
            dag.add_node(*node)?;
        }
        for e in self.edges() {
            if let Some((from, to)) = e.parent_child() {
                dag.insert_directed(from, to)?;
            }
        }
        Ok(dag)
    }

    /// Convert to a [`Dag`] only when no undirected or conflict edges remain.
    ///
    /// # Errors
    ///
    /// [`GraphError::InvalidEndpoints`] if Tail–Tail or Conflict–Conflict remain.
    pub fn try_into_dag(&self) -> Result<Dag, GraphError> {
        for e in self.edges() {
            if e.is_undirected() {
                return Err(GraphError::InvalidEndpoints {
                    message: "cannot complete Cpdag to Dag while undirected edges remain",
                });
            }
            if e.is_conflict() {
                return Err(GraphError::InvalidEndpoints {
                    message: "cannot complete Cpdag to Dag while conflict edges remain",
                });
            }
        }
        self.to_directed_skeleton()
    }

    /// Map dense id to [`VariableId`] for static nodes.
    #[must_use]
    pub fn variable_id(&self, id: DenseNodeId) -> Option<VariableId> {
        match self.nodes.get(id.as_usize())? {
            NodeRef::Static(v) => Some(*v),
            _ => None,
        }
    }
}

/// Pending review for a static CPDAG before completion to a [`Dag`].
#[derive(Clone, Debug)]
pub struct CpdagReview {
    /// Proposed discovery CPDAG.
    pub graph: Cpdag,
    /// Directed edges awaiting acceptance `(from, to)` as [`VariableId`]s.
    pub pending_edges: Arc<[(VariableId, VariableId)]>,
    /// Undirected edges awaiting orientation `(a, b)` with `a.raw() <= b.raw()`.
    pub pending_undirected: Arc<[(VariableId, VariableId)]>,
    /// Algorithm id that produced the proposal.
    pub algorithm: Arc<str>,
}

impl CpdagReview {
    /// Construct a review listing all directed edges as pending and undirected as pending orientation.
    #[must_use]
    pub fn from_cpdag(graph: Cpdag, algorithm: impl Into<Arc<str>>) -> Self {
        let mut pending = Vec::new();
        let mut undirected = Vec::new();
        for e in graph.edges() {
            if let Some((from, to)) = e.parent_child() {
                if let (Some(fv), Some(tv)) = (graph.variable_id(from), graph.variable_id(to)) {
                    pending.push((fv, tv));
                }
            } else if e.is_undirected()
                && let (Some(av), Some(bv)) = (graph.variable_id(e.a), graph.variable_id(e.b))
            {
                if av.raw() <= bv.raw() {
                    undirected.push((av, bv));
                } else {
                    undirected.push((bv, av));
                }
            }
        }
        Self {
            graph,
            pending_edges: Arc::from(pending),
            pending_undirected: Arc::from(undirected),
            algorithm: algorithm.into(),
        }
    }

    /// Accept a pending directed edge (no-op if absent).
    #[must_use]
    pub fn accept_edge(mut self, from: VariableId, to: VariableId) -> Self {
        self.pending_edges = crate::types::without_pending(&self.pending_edges, (from, to));
        self
    }

    /// Orient an undirected edge as `from -> to` and remove it from pending undirected.
    ///
    /// # Errors
    ///
    /// Missing undirected edge, cycle, or unknown nodes.
    pub fn orient_edge(mut self, from: VariableId, to: VariableId) -> Result<Self, GraphError> {
        let from_id = self.resolve_var(from)?;
        let to_id = self.resolve_var(to)?;
        self.graph.orient_undirected(from_id, to_id)?;
        (self.pending_edges, self.pending_undirected) =
            crate::types::orient_pending(&self.pending_edges, &self.pending_undirected, from, to);
        Ok(self)
    }

    /// Whether all directed edges are accepted and no undirected edges remain.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.pending_edges.is_empty() && self.pending_undirected.is_empty()
    }

    /// Complete to a [`Dag`] after review.
    ///
    /// # Errors
    ///
    /// Incomplete review or conversion failure.
    pub fn try_into_dag(self) -> Result<Dag, GraphError> {
        if !self.is_complete() {
            return Err(GraphError::InvalidEndpoints {
                message: "CpdagReview is incomplete; accept directed and orient undirected edges first",
            });
        }
        self.graph.try_into_dag()
    }

    fn resolve_var(&self, var: VariableId) -> Result<DenseNodeId, GraphError> {
        for i in 0..self.graph.node_count() {
            let id = DenseNodeId::from_index(i);
            if self.graph.variable_id(id) == Some(var) {
                return Ok(id);
            }
        }
        Err(GraphError::UnknownNode { id: var.raw() })
    }
}

/// Temporal CPDAG over lagged variable nodes .
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TemporalCpdag {
    nodes: Vec<NodeRef>,
    adj: Vec<Vec<AdjEntry>>,
}

impl TemporalCpdag {
    crate::marked_storage::impl_cpdag_accessors!();

    /// Empty temporal CPDAG.
    #[must_use]
    pub fn empty() -> Self {
        Self { nodes: Vec::new(), adj: Vec::new() }
    }

    /// Add a lagged or context node.
    ///
    /// Context nodes are allowed for J-PCMCI+ / multi-dataset graphs. A context is exogenous:
    /// edges into it from a system node are refused ([`GraphError::ContextCaused`]).
    /// Static nodes remain rejected (use a static CPDAG / DAG).
    ///
    /// # Errors
    ///
    /// Static refs or capacity overflow.
    pub fn add_node(&mut self, node: NodeRef) -> Result<DenseNodeId, GraphError> {
        match node {
            NodeRef::Lagged { .. } | NodeRef::Context { .. } => {}
            NodeRef::Static(_) | NodeRef::Unfolded { .. } => {
                return Err(GraphError::InvalidEndpoints {
                    message: "TemporalCpdag accepts Lagged or Context nodes (not Static)",
                });
            }
        }
        let id = u32::try_from(self.nodes.len()).map_err(|_| GraphError::TooManyNodes)?;
        self.nodes.push(node);
        self.adj.push(Vec::new());
        Ok(DenseNodeId::from_raw(id))
    }

    /// Convenience: add `variable` at `lag`.
    ///
    /// # Errors
    ///
    /// Capacity overflow.
    pub fn add_lagged(
        &mut self,
        variable: VariableId,
        lag: Lag,
    ) -> Result<DenseNodeId, GraphError> {
        self.add_node(NodeRef::Lagged { variable, lag })
    }

    /// Convenience: add a context node (optional environment tag).
    ///
    /// # Errors
    ///
    /// Capacity overflow.
    pub fn add_context(
        &mut self,
        variable: VariableId,
        environment: Option<antecedent_core::EnvironmentId>,
    ) -> Result<DenseNodeId, GraphError> {
        self.add_node(NodeRef::Context { variable, environment })
    }

    /// Insert a CPDAG-legal marked edge (directed or undirected).
    ///
    /// # Errors
    ///
    /// Unknown nodes, duplicates, illegal marks, contemporaneous self-edges,
    /// lagged self-loops (reported as [`GraphError::Cycle`]), directed cycles,
    /// future→past directed edges ([`GraphError::FutureToPast`]), or a directed edge from a
    /// lagged node into a context ([`GraphError::ContextCaused`]).
    pub fn insert_marked(&mut self, edge: MarkedEdge) -> Result<(), GraphError> {
        if !edge.is_cpdag_legal() {
            return Err(GraphError::InvalidEndpoints {
                message: "CPDAG accepts only Tail–Arrow, Tail–Tail, or Conflict–Conflict marks",
            });
        }
        self.validate_node(edge.a)?;
        self.validate_node(edge.b)?;
        // Match TemporalDag::insert_directed: compare NodeRefs, not dense ids,
        // so duplicate nodes at the same (variable, lag) are also self-edges.
        if let (
            NodeRef::Lagged { variable: v1, lag: l1 },
            NodeRef::Lagged { variable: v2, lag: l2 },
        ) = (self.nodes[edge.a.as_usize()], self.nodes[edge.b.as_usize()])
            && v1 == v2
            && l1 == l2
            && l1.is_contemporaneous()
        {
            return Err(GraphError::ContemporaneousSelfEdge { variable: v1 });
        }
        if edge.a == edge.b {
            // A lagged self-loop on a single node is a cycle once oriented,
            // matching TemporalDag which reports Cycle for dense self-loops.
            return Err(GraphError::Cycle { from: edge.a.raw(), to: edge.b.raw() });
        }
        if let Some((from, to)) = edge.parent_child() {
            self.reject_invalid_orientation(from, to)?;
        }
        marked_storage::insert_marked_finish(&mut self.adj, edge)
    }

    /// Refuse an orientation `from -> to` that violates time order or context exogeneity.
    ///
    /// A context node is an exogenous regime indicator at the present: no lagged (system)
    /// node may cause it ([`GraphError::ContextCaused`]), and it may not cause a node of the
    /// past ([`GraphError::FutureToPast`], the context counted as contemporaneous). A context
    /// may cause a contemporaneous system node, another context, or a time-context slice at
    /// lag zero.
    fn reject_invalid_orientation(
        &self,
        from: DenseNodeId,
        to: DenseNodeId,
    ) -> Result<(), GraphError> {
        match (self.nodes[from.as_usize()], self.nodes[to.as_usize()]) {
            (NodeRef::Lagged { .. }, NodeRef::Context { .. }) => {
                Err(GraphError::ContextCaused { from: from.raw(), to: to.raw() })
            }
            (NodeRef::Context { .. }, NodeRef::Lagged { lag, .. }) if !lag.is_contemporaneous() => {
                Err(GraphError::FutureToPast {
                    from: from.raw(),
                    to: to.raw(),
                    from_lag: Lag::CONTEMPORANEOUS,
                    to_lag: lag,
                })
            }
            _ => crate::types::reject_future_to_past(&self.nodes, from, to),
        }
    }

    /// The lagged node a [`TemporalDag`] holds in place of `node`.
    ///
    /// A lagged node is itself. An untagged context is the contemporaneous node of its
    /// variable, a root (a context is never caused by a system node).
    fn dag_node(&self, id: usize) -> Result<NodeRef, GraphError> {
        match self.nodes[id] {
            node @ NodeRef::Lagged { .. } => Ok(node),
            NodeRef::Context { variable, environment } => {
                let node = u32::try_from(id).map_err(|_| GraphError::TooManyNodes)?;
                if environment.is_some() {
                    return Err(GraphError::ContextNotRepresentable {
                        node,
                        reason: "the context carries an environment tag and a lagged node has none",
                    });
                }
                let slot = NodeRef::Lagged { variable, lag: Lag::CONTEMPORANEOUS };
                let taken = self.nodes.iter().enumerate().any(|(i, other)| {
                    i != id
                        && (*other == slot
                            || matches!(other, NodeRef::Context { variable: v, .. } if *v == variable && i < id))
                });
                if taken {
                    return Err(GraphError::ContextNotRepresentable {
                        node,
                        reason: "the contemporaneous slot of the context variable is already occupied",
                    });
                }
                Ok(slot)
            }
            _ => Err(GraphError::InvalidEndpoints {
                message: "TemporalCpdag holds only Lagged or Context nodes",
            }),
        }
    }

    /// The node labels of the [`TemporalDag`] this graph converts to, in node order.
    ///
    /// # Errors
    ///
    /// [`GraphError::ContextNotRepresentable`] for a context node a lagged node cannot stand for.
    pub(crate) fn dag_nodes(&self) -> Result<Vec<NodeRef>, GraphError> {
        (0..self.nodes.len()).map(|i| self.dag_node(i)).collect()
    }

    /// Insert directed edge `from -> to`.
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

    /// Insert undirected edge `a — b`.
    ///
    /// # Errors
    ///
    /// See [`Self::insert_marked`].
    pub fn insert_undirected(&mut self, a: DenseNodeId, b: DenseNodeId) -> Result<(), GraphError> {
        self.insert_marked(MarkedEdge::undirected(a, b))
    }

    /// Orient an existing undirected edge as `from -> to`.
    ///
    /// # Errors
    ///
    /// Missing edge, already directed, cycle, unknown nodes, or a future→past
    /// orientation ([`GraphError::FutureToPast`]).
    pub fn orient_undirected(
        &mut self,
        from: DenseNodeId,
        to: DenseNodeId,
    ) -> Result<(), GraphError> {
        self.validate_node(from)?;
        self.validate_node(to)?;
        self.reject_invalid_orientation(from, to)?;
        marked_storage::orient_undirected_finish(&mut self.adj, from, to)
    }

    /// Undo [`Self::orient_undirected`]: return the edge `from -> to` it oriented to `Tail–Tail`
    /// in place, so the adjacency lists are what they were before the orientation.
    pub(crate) fn restore_undirected(
        &mut self,
        from: DenseNodeId,
        to: DenseNodeId,
    ) -> Result<(), GraphError> {
        marked_storage::set_marks(&mut self.adj, from, to, Endpoint::Tail, Endpoint::Tail)
    }
    ///
    /// # Errors
    ///
    /// Missing edge or unknown nodes.
    pub fn mark_conflict(&mut self, a: DenseNodeId, b: DenseNodeId) -> Result<(), GraphError> {
        self.validate_node(a)?;
        self.validate_node(b)?;
        marked_storage::mark_conflict_finish(&mut self.adj, a, b)
    }

    /// Build from a directed [`TemporalDag`] (all edges become directed marks).
    #[must_use]
    pub fn from_temporal_dag(dag: &TemporalDag) -> Self {
        let mut g = Self::empty();
        for node in dag.nodes() {
            let _ = g.add_node(*node);
        }
        for e in dag.edges() {
            if let Some((from, to)) = e.parent_child() {
                let _ = g.insert_directed(from, to);
            }
        }
        g
    }

    /// Extract a directed [`TemporalDag`] from directed edges only (drops undirected).
    ///
    /// # Errors
    ///
    /// Propagates insert failures (should not happen for a valid CPDAG's directed subset).
    pub fn to_directed_skeleton(&self) -> Result<TemporalDag, GraphError> {
        let mut dag = TemporalDag::empty();
        for node in self.dag_nodes()? {
            dag.add_node(node)?;
        }
        for e in self.edges() {
            if let Some((from, to)) = e.parent_child() {
                dag.insert_directed(from, to)?;
            }
        }
        Ok(dag)
    }

    /// Convert to a [`TemporalDag`] only when no undirected or conflict edges remain.
    ///
    /// A [`TemporalDag`] holds lagged nodes only, so an untagged context node becomes the
    /// contemporaneous node of its variable: an exogenous root, since no system node may
    /// cause a context. Node order, and so every dense id, is kept.
    ///
    /// # Errors
    ///
    /// [`GraphError::InvalidEndpoints`] if any Tail–Tail or Conflict–Conflict edge remains,
    /// [`GraphError::ContextNotRepresentable`] for a context node that carries an environment
    /// tag or whose variable already occupies the contemporaneous slot, or insert failure.
    pub fn try_into_temporal_dag(&self) -> Result<TemporalDag, GraphError> {
        for e in self.edges() {
            if e.is_undirected() {
                return Err(GraphError::InvalidEndpoints {
                    message: "cannot complete TemporalCpdag to TemporalDag while undirected edges remain",
                });
            }
            if e.is_conflict() {
                return Err(GraphError::InvalidEndpoints {
                    message: "cannot complete TemporalCpdag to TemporalDag while conflict edges remain",
                });
            }
        }
        self.to_directed_skeleton()
    }

    /// Map dense id to a serializable [`TemporalNodeKey`].
    #[must_use]
    pub fn temporal_key(&self, id: DenseNodeId) -> Option<TemporalNodeKey> {
        match self.nodes.get(id.as_usize())? {
            NodeRef::Lagged { variable, lag } => {
                let offset = -i32::try_from(lag.raw()).ok()?;
                Some(TemporalNodeKey { variable: *variable, offset })
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Endpoint;

    #[test]
    fn cpdag_refuses_a_second_node_with_the_same_static_label() {
        let label = |raw: u32| NodeRef::Static(antecedent_core::VariableId::from_raw(raw));
        let mut g = Cpdag::empty();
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
    fn static_undirected_then_orient() {
        let mut g = Cpdag::with_variables(2);
        let x = DenseNodeId::from_raw(0);
        let y = DenseNodeId::from_raw(1);
        g.insert_undirected(x, y).unwrap();
        assert!(g.edge_between(x, y).unwrap().is_undirected());
        g.orient_undirected(x, y).unwrap();
        let e = g.edge_between(x, y).unwrap();
        assert_eq!(e.parent_child(), Some((x, y)));
        assert_eq!(g.children(x), vec![y]);
        assert!(g.undirected_neighbors(x).is_empty());
        assert!(g.try_into_dag().is_ok());
    }

    #[test]
    fn static_review_orient_and_accept() {
        let mut g = Cpdag::with_variables(2);
        let x = DenseNodeId::from_raw(0);
        let y = DenseNodeId::from_raw(1);
        g.insert_undirected(x, y).unwrap();
        let review = CpdagReview::from_cpdag(g, "pc");
        assert!(!review.is_complete());
        let v0 = VariableId::from_raw(0);
        let v1 = VariableId::from_raw(1);
        let review = review.orient_edge(v0, v1).unwrap().accept_edge(v0, v1);
        assert!(review.is_complete());
        let dag = review.try_into_dag().unwrap();
        assert!(dag.reaches(x, y));
    }

    #[test]
    fn static_rejects_non_static_nodes() {
        let mut g = Cpdag::empty();
        assert!(
            g.add_node(NodeRef::Lagged {
                variable: VariableId::from_raw(0),
                lag: Lag::CONTEMPORANEOUS,
            })
            .is_err()
        );
    }

    #[test]
    fn undirected_then_orient() {
        let mut g = TemporalCpdag::empty();
        let x = g.add_lagged(VariableId::from_raw(0), Lag::CONTEMPORANEOUS).unwrap();
        let y = g.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
        g.insert_undirected(x, y).unwrap();
        assert!(g.edge_between(x, y).unwrap().is_undirected());
        g.orient_undirected(x, y).unwrap();
        let e = g.edge_between(x, y).unwrap();
        assert_eq!(e.parent_child(), Some((x, y)));
        assert_eq!(g.children(x), vec![y]);
        assert!(g.undirected_neighbors(x).is_empty());
    }

    #[test]
    fn mark_conflict_sets_x_x() {
        let mut g = TemporalCpdag::empty();
        let x = g.add_lagged(VariableId::from_raw(0), Lag::CONTEMPORANEOUS).unwrap();
        let y = g.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
        g.insert_undirected(x, y).unwrap();
        g.mark_conflict(x, y).unwrap();
        let e = g.edge_between(x, y).unwrap();
        assert!(e.is_conflict());
        assert_eq!(g.conflict_edge_count(), 1);
        assert!(g.undirected_neighbors(x).is_empty());
        assert!(g.try_into_temporal_dag().is_err());
    }

    #[test]
    fn rejects_circle_marks() {
        let mut g = TemporalCpdag::empty();
        let x = g.add_lagged(VariableId::from_raw(0), Lag::CONTEMPORANEOUS).unwrap();
        let y = g.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
        let edge = MarkedEdge {
            a: x,
            b: y,
            at_a: Endpoint::Circle,
            at_b: Endpoint::Arrow,
            middle: crate::types::MiddleMark::Empty,
        };
        assert!(matches!(g.insert_marked(edge), Err(GraphError::InvalidEndpoints { .. })));
    }

    #[test]
    fn from_temporal_dag_preserves_directed() {
        let mut dag = TemporalDag::empty();
        let a = dag.add_lagged(VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
        let b = dag.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
        dag.insert_directed(a, b).unwrap();
        let cpdag = TemporalCpdag::from_temporal_dag(&dag);
        assert_eq!(cpdag.edge_between(a, b).unwrap().parent_child(), Some((a, b)));
        let back = cpdag.to_directed_skeleton().unwrap();
        assert!(back.reaches(a, b));
    }

    #[test]
    fn rejects_contemporaneous_self_edges() {
        let mut g = TemporalCpdag::empty();
        let x = g.add_lagged(VariableId::from_raw(0), Lag::CONTEMPORANEOUS).unwrap();
        assert!(matches!(
            g.insert_undirected(x, x),
            Err(GraphError::ContemporaneousSelfEdge { .. })
        ));
        assert!(matches!(g.insert_directed(x, x), Err(GraphError::ContemporaneousSelfEdge { .. })));
        // Duplicate node at the same (variable, lag) is still a self-edge.
        let x2 = g.add_lagged(VariableId::from_raw(0), Lag::CONTEMPORANEOUS).unwrap();
        assert!(matches!(
            g.insert_directed(x, x2),
            Err(GraphError::ContemporaneousSelfEdge { .. })
        ));
        assert!(g.edges().is_empty());
    }

    #[test]
    fn rejects_lagged_self_loops() {
        let mut g = TemporalCpdag::empty();
        let x1 = g.add_lagged(VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
        assert!(matches!(g.insert_undirected(x1, x1), Err(GraphError::Cycle { .. })));
        assert!(matches!(g.insert_directed(x1, x1), Err(GraphError::Cycle { .. })));
        assert_eq!(g.undirected_edge_count(), 0);
        assert!(g.edges().is_empty());
    }

    #[test]
    fn accepts_context_nodes_without_coercing() {
        use antecedent_core::EnvironmentId;
        let mut g = TemporalCpdag::empty();
        let c = g.add_context(VariableId::from_raw(0), Some(EnvironmentId::from_raw(1))).unwrap();
        let y = g.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
        match g.nodes()[c.as_usize()] {
            NodeRef::Context { variable, environment } => {
                assert_eq!(variable, VariableId::from_raw(0));
                assert_eq!(environment, Some(EnvironmentId::from_raw(1)));
            }
            _ => panic!("expected Context node"),
        }
        g.insert_directed(c, y).unwrap();
        assert_eq!(g.edge_between(c, y).unwrap().parent_child(), Some((c, y)));
        assert!(g.add_node(NodeRef::Static(VariableId::from_raw(2))).is_err());
    }

    #[test]
    fn rejects_future_to_past_directed_and_orient() {
        let mut g = TemporalCpdag::empty();
        let present = g.add_lagged(VariableId::from_raw(0), Lag::CONTEMPORANEOUS).unwrap();
        let past = g.add_lagged(VariableId::from_raw(1), Lag::from_raw(1)).unwrap();
        assert!(matches!(g.insert_directed(present, past), Err(GraphError::FutureToPast { .. })));
        g.insert_undirected(present, past).unwrap();
        assert!(matches!(g.orient_undirected(present, past), Err(GraphError::FutureToPast { .. })));
        g.orient_undirected(past, present).unwrap();
        assert_eq!(g.edge_between(past, present).unwrap().parent_child(), Some((past, present)));
    }

    #[test]
    fn marked_edge_undirected_canonical() {
        let a = DenseNodeId::from_raw(2);
        let b = DenseNodeId::from_raw(1);
        let e = MarkedEdge::undirected(a, b);
        assert!(e.is_undirected());
        assert!(e.is_cpdag_legal());
        assert_eq!(e.a.raw(), 1);
        assert_eq!(e.b.raw(), 2);
    }
}
