//! m-separation for ADMGs, and class-wide m-separation for PAGs.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::admg::Admg;
use crate::dsep::{
    BayesBallGraph, DSeparationWorkspace, PathStep, SeparationCertificate, SeparationResult,
    add_undirected,
};
use crate::error::GraphError;
use crate::pag::{ClassMembers, Pag};
use crate::types::{DenseNodeId, Endpoint};
use crate::workspace::BitSet;

// --- ADMG m-separation (ancestral moralization) ---

impl Admg {
    /// Whether `x` is m-separated from `y` given `z` (boolean; no path alloc).
    ///
    /// # Errors
    ///
    /// Unknown node ids.
    pub fn is_m_separated(
        &self,
        x: DenseNodeId,
        y: DenseNodeId,
        z: &[DenseNodeId],
        ws: &mut DSeparationWorkspace,
    ) -> Result<bool, GraphError> {
        self.validate_node(x)?;
        self.validate_node(y)?;
        for &v in z {
            self.validate_node(v)?;
        }
        if x == y {
            return Ok(false);
        }
        if z.iter().any(|&v| v == x || v == y) {
            return Ok(false);
        }
        Ok(!self.bayes_m_connected(&[x], &[y], z, ws))
    }

    /// Whether every node in `sources` is m-separated from every node in `targets`
    /// given `z`.
    ///
    /// One Bayes-ball search, the set form of the same m-separation criterion as
    /// [`Self::is_m_separated`]. Empty `sources` or `targets` is vacuously separated.
    /// A shared endpoint, or a conditioning node that is itself an endpoint, is not
    /// separated, matching the pairwise query.
    ///
    /// # Errors
    ///
    /// Unknown node ids.
    pub fn is_m_separated_sets(
        &self,
        sources: &[DenseNodeId],
        targets: &[DenseNodeId],
        z: &[DenseNodeId],
        ws: &mut DSeparationWorkspace,
    ) -> Result<bool, GraphError> {
        for &node in sources.iter().chain(targets).chain(z) {
            self.validate_node(node)?;
        }
        if sources.is_empty() || targets.is_empty() {
            return Ok(true);
        }
        let mut target_set = BitSet::with_len(self.node_count());
        for &target in targets {
            target_set.try_insert(target)?;
        }
        for &source in sources {
            if target_set.contains(source) || z.contains(&source) {
                return Ok(false);
            }
        }
        for &target in targets {
            if z.contains(&target) {
                return Ok(false);
            }
        }
        Ok(!self.bayes_m_connected(sources, targets, z, ws))
    }

    /// m-separation with witness.
    ///
    /// # Errors
    ///
    /// Unknown nodes.
    pub fn m_separation(
        &self,
        x: DenseNodeId,
        y: DenseNodeId,
        z: &[DenseNodeId],
        ws: &mut DSeparationWorkspace,
    ) -> Result<SeparationResult, GraphError> {
        self.validate_node(x)?;
        self.validate_node(y)?;
        for &v in z {
            self.validate_node(v)?;
        }
        if x == y {
            return Ok(SeparationResult::Connected { active_path: vec![PathStep { node: x }] });
        }
        if z.iter().any(|&v| v == x || v == y) {
            return Ok(SeparationResult::Connected {
                active_path: vec![PathStep { node: x }, PathStep { node: y }],
            });
        }
        if let Some(path) = self.m_sep_active_path(x, y, z, ws) {
            Ok(SeparationResult::Connected { active_path: path })
        } else {
            Ok(SeparationResult::Separated {
                conditioning: z.to_vec(),
                certificate: SeparationCertificate { conditioning: z.to_vec() },
            })
        }
    }

    fn bayes_m_connected(
        &self,
        sources: &[DenseNodeId],
        targets: &[DenseNodeId],
        z: &[DenseNodeId],
        ws: &mut DSeparationWorkspace,
    ) -> bool {
        crate::dsep::bayes_ball_reaches(
            ws,
            BayesBallGraph {
                parents: self.parent_rows(),
                children: self.child_rows(),
                bidirected: self.bidirected_rows(),
                overlay: None,
            },
            sources,
            targets,
            z,
        )
    }

    /// Moral-graph answer for the same query [`Self::is_m_separated`] answers with Bayes-ball.
    #[cfg(test)]
    fn moral_m_separated(
        &self,
        x: DenseNodeId,
        y: DenseNodeId,
        z: &[DenseNodeId],
        ws: &mut DSeparationWorkspace,
    ) -> bool {
        self.m_sep_bool(x, y, z, ws)
    }

    #[cfg(test)]
    fn m_sep_bool(
        &self,
        x: DenseNodeId,
        y: DenseNodeId,
        z: &[DenseNodeId],
        ws: &mut DSeparationWorkspace,
    ) -> bool {
        self.build_moral_ancestral(x, y, z, ws);
        // Remove conditioning nodes from undirected graph by skipping them in BFS.
        !ws.moral_reaches(x, y, false)
    }

    fn m_sep_active_path(
        &self,
        x: DenseNodeId,
        y: DenseNodeId,
        z: &[DenseNodeId],
        ws: &mut DSeparationWorkspace,
    ) -> Option<Vec<PathStep>> {
        self.build_moral_ancestral(x, y, z, ws);
        if !ws.moral_reaches(x, y, true) {
            return None;
        }
        let mut path = Vec::new();
        let mut cur = Some(y);
        while let Some(n) = cur {
            path.push(PathStep { node: n });
            if n == x {
                break;
            }
            cur = ws.pred[n.as_usize()];
        }
        path.reverse();
        Some(path)
    }

    /// Ancestral closure of {x,y}∪z, then moralize directed + bidirected edges.
    fn build_moral_ancestral(
        &self,
        x: DenseNodeId,
        y: DenseNodeId,
        z: &[DenseNodeId],
        ws: &mut DSeparationWorkspace,
    ) {
        self.build_moral_of_seeds(&[x, y], z, ws);
    }

    /// Ancestral closure of `seeds ∪ z`, then moralize directed + bidirected edges.
    fn build_moral_of_seeds(
        &self,
        seeds: &[DenseNodeId],
        z: &[DenseNodeId],
        ws: &mut DSeparationWorkspace,
    ) {
        let n = self.node_count();
        ws.prepare(n);
        ws.conditioning.clear();
        for &v in z {
            ws.conditioning.insert(v);
        }

        // Ancestral set of seeds ∪ z (directed ancestors).
        ws.frontier.clear();
        ws.frontier.extend_from_slice(seeds);
        ws.frontier.extend_from_slice(z);
        self.ancestors_of(&ws.frontier, &mut ws.ancestral, &mut ws.graph_ws);
        ws.frontier.clear();

        self.moralize_ancestral_set(ws);
    }

    /// Richardson (2003) moralization on `ws.ancestral`: directed + bidirected undirected
    /// edges, then clique each bidirected district `C ∪ pa(C)`.
    fn moralize_ancestral_set(&self, ws: &mut DSeparationWorkspace) {
        let n = self.node_count();
        for i in 0..n {
            let u = DenseNodeId::from_index(i);
            if !ws.ancestral.contains(u) {
                continue;
            }
            for &c in self.children(u) {
                if ws.ancestral.contains(c) {
                    add_undirected(&mut ws.undirected, &mut ws.undirected_member, u, c);
                }
            }
            for &b in self.bidirected_neighbors(u) {
                if b.raw() > u.raw() && ws.ancestral.contains(b) {
                    add_undirected(&mut ws.undirected, &mut ws.undirected_member, u, b);
                }
            }
        }

        // Bidirected-connected districts in the ancestral subgraph; clique C ∪ pa(C).
        let n_districts = self.districts_into(
            Some(&ws.ancestral),
            &mut ws.district_label,
            &mut ws.district_stack,
        ) as usize;
        let mut groups = core::mem::take(&mut ws.district_groups);
        groups.iter_mut().for_each(Vec::clear);
        groups.resize_with(n_districts.max(groups.len()), Vec::new);
        for (i, &label) in ws.district_label.iter().enumerate() {
            if label != u32::MAX {
                groups[label as usize].push(DenseNodeId::from_index(i));
            }
        }
        let mut clique = core::mem::take(&mut ws.clique);
        for members in &groups[..n_districts] {
            clique.clear();
            for &u in members {
                if !ws.clique_mark.contains(u) {
                    ws.clique_mark.insert(u);
                    clique.push(u);
                }
                for &p in self.parents(u) {
                    if ws.ancestral.contains(p) && !ws.clique_mark.contains(p) {
                        ws.clique_mark.insert(p);
                        clique.push(p);
                    }
                }
            }
            for (ai, &a) in clique.iter().enumerate() {
                for &b in &clique[ai + 1..] {
                    add_undirected(&mut ws.undirected, &mut ws.undirected_member, a, b);
                }
            }
            for &u in &clique {
                ws.clique_mark.remove(u);
            }
        }
        ws.clique = clique;
        ws.district_groups = groups;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::admg::Admg;

    #[test]
    fn set_separation_matches_every_pair() {
        // Collider 0 -> 2 <- 1, plus 2 -> 3. An extra descendant must not
        // open the collider when the set query is the empty conditioning set.
        let mut g = Admg::with_variables(4);
        let n = |i| DenseNodeId::from_raw(i);
        g.insert_directed(n(0), n(2)).unwrap();
        g.insert_directed(n(1), n(2)).unwrap();
        g.insert_directed(n(2), n(3)).unwrap();
        let mut ws = DSeparationWorkspace::default();
        let cases: &[(&[DenseNodeId], &[DenseNodeId], &[DenseNodeId])] = &[
            (&[n(0)], &[n(1)], &[]),
            (&[n(0)], &[n(1)], &[n(2)]),
            (&[n(0), n(1)], &[n(3)], &[]),
            (&[n(0)], &[n(3)], &[n(2)]),
            (&[n(0)], &[n(0)], &[]),
            (&[], &[n(1)], &[]),
            (&[n(3)], &[], &[n(2)]),
        ];
        for &(sources, targets, z) in cases {
            let sets = g.is_m_separated_sets(sources, targets, z, &mut ws).unwrap();
            let pairwise = sources.iter().all(|&source| {
                targets.iter().all(|&target| g.is_m_separated(source, target, z, &mut ws).unwrap())
            });
            assert_eq!(sets, pairwise, "sources={sources:?} targets={targets:?} z={z:?}");
        }
    }

    #[test]
    fn endpoint_in_z_is_not_m_separated() {
        let mut g = Admg::with_variables(2);
        let x = DenseNodeId::from_raw(0);
        let y = DenseNodeId::from_raw(1);
        g.insert_directed(x, y).unwrap();
        let mut ws = DSeparationWorkspace::default();
        assert!(!g.is_m_separated(x, y, &[x], &mut ws).unwrap());
        assert!(!g.is_m_separated(x, y, &[y], &mut ws).unwrap());
    }

    #[test]
    fn bayes_ball_matches_moral_graph_on_fixtures() {
        let n = |i| DenseNodeId::from_raw(i);
        let mut fork = Admg::with_variables(3);
        fork.insert_directed(n(1), n(0)).unwrap();
        fork.insert_directed(n(1), n(2)).unwrap();
        let mut collider = Admg::with_variables(3);
        collider.insert_directed(n(0), n(1)).unwrap();
        collider.insert_directed(n(2), n(1)).unwrap();
        let mut chain = Admg::with_variables(4);
        chain.insert_directed(n(0), n(2)).unwrap();
        chain.insert_directed(n(1), n(2)).unwrap();
        chain.insert_directed(n(2), n(3)).unwrap();
        let mut district = Admg::with_variables(4);
        district.insert_directed(n(0), n(1)).unwrap();
        district.insert_bidirected(n(1), n(2)).unwrap();
        district.insert_directed(n(3), n(2)).unwrap();
        let mut latent = Admg::with_variables(3);
        latent.insert_bidirected(n(0), n(1)).unwrap();
        latent.insert_bidirected(n(1), n(2)).unwrap();
        let graphs = [&fork, &collider, &chain, &district, &latent];
        let mut ws = DSeparationWorkspace::default();
        for g in graphs {
            let count = u32::try_from(g.node_count()).unwrap();
            for x in 0..count {
                for y in 0..count {
                    if x == y {
                        continue;
                    }
                    let others: Vec<u32> = (0..count).filter(|&k| k != x && k != y).collect();
                    for mask in 0..(1u32 << others.len()) {
                        let z: Vec<DenseNodeId> = others
                            .iter()
                            .enumerate()
                            .filter(|(bit, _)| (mask >> bit) & 1 == 1)
                            .map(|(_, &k)| n(k))
                            .collect();
                        let moral = g.moral_m_separated(n(x), n(y), &z, &mut ws);
                        let bayes = !g.bayes_m_connected(&[n(x)], &[n(y)], &z, &mut ws);
                        assert_eq!(bayes, moral, "x={x} y={y} z={z:?}");
                    }
                }
            }
        }
        let sources = [n(0), n(1)];
        let targets = [n(3)];
        let z = [n(2)];
        chain.build_moral_of_seeds(&[n(0), n(1), n(3)], &z, &mut ws);
        let mut target_set = BitSet::with_len(chain.node_count());
        target_set.insert(n(3));
        let moral_sets = !ws.moral_reaches_any(&sources, &target_set);
        let bayes_sets = !chain.bayes_m_connected(&sources, &targets, &z, &mut ws);
        assert_eq!(bayes_sets, moral_sets);
    }
}

// --- PAG m-separation over the whole equivalence class ---

/// m-separation of two nodes in a PAG, as a statement about every MAG it represents.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PagSeparation {
    /// m-separated in every member of the class.
    Separated,
    /// m-connected in every member of the class.
    Connected,
    /// Neither holds for the whole class, or the class could not be examined
    /// (conflict marks, a completion audit that exhausts its search budget or
    /// cannot afford the equivalence audit, or marks that admit no maximal
    /// ancestral graph).
    Undetermined,
}

/// What the marks alone settle about a PAG separation query.
enum MarkDecision {
    /// No path is possibly active: separated in every member.
    Separated,
    /// A definite-status active path connects the nodes in every member.
    Connected(Vec<DenseNodeId>),
    /// The marks settle neither; the path may be active in some member.
    Open(Vec<DenseNodeId>),
}

/// Outcome of the class-wide query, with the path that decided a connection.
enum ClassSeparation {
    Separated,
    Connected(Vec<DenseNodeId>),
    Undetermined,
}

/// Which interior triples a [`TripleSearch`] path may pass through.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TripleRule {
    /// Definite status and active given `z`: what
    /// [`Pag::path_is_definite_status`] and [`Pag::path_active_on_edges`] require of a triple.
    DefiniteActive,
    /// Possibly active given `z` in some member: what `path_possibly_active_given` requires.
    PossiblyActive,
}

/// Search steps left for the exact pass of a [`TripleSearch`], and the caller's bounds it was
/// derived from.
struct Budget {
    left: usize,
    max_paths: usize,
    max_len: usize,
}

impl Budget {
    fn spend(&mut self) -> Result<(), GraphError> {
        if self.left == 0 {
            return Err(GraphError::SearchBudgetExhausted {
                max_paths: self.max_paths,
                max_len: self.max_len,
            });
        }
        self.left -= 1;
        Ok(())
    }
}

/// Parent of a state reached directly from the search's root.
const ROOT: usize = usize::MAX;
/// Parent of a state not reached.
const UNSEEN: usize = usize::MAX - 1;

/// Packed adjacency shared by queries over an immutable ordering of PAG marks.
pub(crate) struct TripleIndex {
    /// Per node, its neighbours with the mark at the node: state `start[v] + i` is `v`
    /// entered from `slots[start[v] + i].0`.
    start: Vec<usize>,
    slots: Vec<(DenseNodeId, Endpoint)>,
    /// For slot `start[v] + i` naming neighbour `w`, the state `w` entered from `v`.
    onward: Vec<usize>,
    origins: Vec<usize>,
}

impl TripleIndex {
    pub(crate) fn new(pag: &Pag) -> Self {
        let n = pag.node_count();
        let mut start = Vec::with_capacity(n + 1);
        let mut slots = Vec::new();
        for v in 0..n {
            start.push(slots.len());
            slots.extend(pag.neighbors(DenseNodeId::from_index(v)).map(|(w, at_v, _)| (w, at_v)));
        }
        start.push(slots.len());
        let mut onward = vec![0; slots.len()];
        let mut origins = vec![0; slots.len()];
        for v in 0..n {
            for slot in start[v]..start[v + 1] {
                let w = slots[slot].0.as_usize();
                let back = (start[w]..start[w + 1])
                    .find(|&s| slots[s].0.as_usize() == v)
                    .expect("adjacency lists are symmetric");
                onward[slot] = back;
                origins[slot] = v;
            }
        }
        Self { start, slots, onward, origins }
    }
}

#[derive(Default)]
struct TripleWalkScratch {
    parent: Vec<usize>,
    /// BFS queue retained until the next walk so it also lists reached states.
    reached: Vec<usize>,
}

/// Shortest simple `x`–`y` path whose every interior triple passes a [`TripleRule`].
///
/// A state is a node together with the neighbour it was entered from, so the triple test
/// at a node sees its predecessor, its own marks on both path edges and whether the
/// predecessor and successor are adjacent. Breadth-first search over these states finds
/// the shortest qualifying walk in time linear in the number of (edge, edge) pairs that
/// share a node. Every simple path is a walk, so an unreachable `y` settles the absence of
/// a path, and a shortest walk that repeats no node is a shortest path. Only when the
/// shortest walk repeats a node does an exact search run: iterative deepening over simple
/// prefixes, each pruned by the shortest walk that avoids the prefix.
struct TripleSearch<'g> {
    pag: &'g Pag,
    index: &'g TripleIndex,
    in_z: Vec<bool>,
    /// In `z`, or a definite directed ancestor of a node of `z`.
    collider_open: Vec<bool>,
    /// In `z`, or a possible ancestor of a node of `z` along edges no mark forbids reading
    /// as directed towards it.
    possibly_open: Vec<bool>,
}

impl<'g> TripleSearch<'g> {
    fn new(pag: &'g Pag, z: &[DenseNodeId]) -> Self {
        let n = pag.node_count();
        let mut in_z = vec![false; n];
        for &v in z {
            in_z[v.as_usize()] = true;
        }
        // Ancestors through one or more edges `a — b` read from `b`'s list as `(a, at_b, at_a)`.
        let ancestors_of_z = |reads_into: fn(Endpoint, Endpoint) -> bool| {
            let mut reached = vec![false; n];
            let mut stack: Vec<DenseNodeId> = z.to_vec();
            while let Some(b) = stack.pop() {
                for (a, at_b, at_a) in pag.neighbors(b) {
                    if reads_into(at_a, at_b) && !reached[a.as_usize()] {
                        reached[a.as_usize()] = true;
                        stack.push(a);
                    }
                }
            }
            reached.iter().zip(&in_z).map(|(&r, &zz)| r || zz).collect::<Vec<bool>>()
        };
        let collider_open =
            ancestors_of_z(|at_a, at_b| at_a == Endpoint::Tail && at_b == Endpoint::Arrow);
        let possibly_open =
            ancestors_of_z(|at_a, at_b| at_a != Endpoint::Arrow && at_b != Endpoint::Tail);
        Self { pag, index: pag.triple_index(), in_z, collider_open, possibly_open }
    }

    /// Node a state stands at.
    fn node_of(&self, state: usize) -> usize {
        self.index.origins[state]
    }

    /// Whether a path may pass `pred — v — succ`, where `at_pred` and `at_succ` are the
    /// marks at `v` on the two path edges.
    fn passes(
        &self,
        rule: TripleRule,
        (pred, v, succ): (DenseNodeId, usize, DenseNodeId),
        at_pred: Endpoint,
        at_succ: Endpoint,
    ) -> bool {
        let arrows = at_pred == Endpoint::Arrow && at_succ == Endpoint::Arrow;
        let conflict = at_pred == Endpoint::Conflict || at_succ == Endpoint::Conflict;
        match rule {
            TripleRule::DefiniteActive => {
                if arrows {
                    return self.collider_open[v];
                }
                let non_collider = at_pred == Endpoint::Tail
                    || at_succ == Endpoint::Tail
                    || (!conflict && !self.pag.has_edge(pred, succ));
                non_collider && !self.in_z[v]
            }
            TripleRule::PossiblyActive => {
                let may_be_arrow = |m: Endpoint| m != Endpoint::Tail;
                let may_collide = may_be_arrow(at_pred)
                    && may_be_arrow(at_succ)
                    && (arrows || conflict || self.pag.has_edge(pred, succ));
                (!arrows && !self.in_z[v]) || (may_collide && self.possibly_open[v])
            }
        }
    }

    /// Breadth-first search from `x` (no predecessor) or from a state, never entering a
    /// `banned` node, to the first state at `y`. Returns the walk from the root state's
    /// predecessor (or from `x`) to `y`.
    fn shortest_walk(
        &self,
        rule: TripleRule,
        root: Result<DenseNodeId, usize>,
        y: DenseNodeId,
        banned: &[bool],
        scratch: &mut TripleWalkScratch,
    ) -> Option<Vec<DenseNodeId>> {
        let TripleWalkScratch { parent, reached } = scratch;
        parent.resize(self.index.slots.len(), UNSEEN);
        for state in reached.drain(..) {
            parent[state] = UNSEEN;
        }
        let walk_to = |parent: &[usize], mut state: usize| {
            let mut walk = Vec::new();
            loop {
                walk.push(DenseNodeId::from_index(self.node_of(state)));
                if parent[state] == ROOT {
                    walk.push(self.index.slots[state].0);
                    break;
                }
                state = parent[state];
            }
            walk.reverse();
            walk
        };
        match root {
            Ok(x) => {
                for slot in self.index.start[x.as_usize()]..self.index.start[x.as_usize() + 1] {
                    let w = self.index.slots[slot].0;
                    if banned[w.as_usize()] {
                        continue;
                    }
                    let state = self.index.onward[slot];
                    if parent[state] != UNSEEN {
                        continue;
                    }
                    parent[state] = ROOT;
                    reached.push(state);
                    if w == y {
                        return Some(walk_to(parent.as_slice(), state));
                    }
                }
            }
            Err(state) => {
                parent[state] = ROOT;
                reached.push(state);
            }
        }
        let mut next_in_queue = 0;
        while let Some(&state) = reached.get(next_in_queue) {
            next_in_queue += 1;
            let v = self.node_of(state);
            let (pred, at_pred) = self.index.slots[state];
            for slot in self.index.start[v]..self.index.start[v + 1] {
                let (succ, at_succ) = self.index.slots[slot];
                if succ == pred || banned[succ.as_usize()] {
                    continue;
                }
                let next = self.index.onward[slot];
                if parent[next] != UNSEEN || !self.passes(rule, (pred, v, succ), at_pred, at_succ) {
                    continue;
                }
                parent[next] = state;
                reached.push(next);
                if succ == y {
                    return Some(walk_to(parent.as_slice(), next));
                }
            }
        }
        None
    }

    /// Shortest simple `x`–`y` path all of whose interior triples pass `rule`, if any.
    ///
    /// # Errors
    ///
    /// [`GraphError::SearchBudgetExhausted`] only when the shortest qualifying walk repeats
    /// a node and the exact search runs out of `budget`.
    fn shortest_path(
        &self,
        rule: TripleRule,
        x: DenseNodeId,
        y: DenseNodeId,
        budget: &mut Budget,
        scratch: &mut TripleWalkScratch,
    ) -> Result<Option<Vec<DenseNodeId>>, GraphError> {
        let n = self.in_z.len();
        let mut banned = vec![false; n];
        banned[x.as_usize()] = true;
        let Some(walk) = self.shortest_walk(rule, Ok(x), y, &banned, scratch) else {
            return Ok(None);
        };
        let mut seen = vec![false; n];
        if is_simple(&walk, &mut seen) {
            return Ok(Some(walk));
        }
        // Every simple path is a walk, so none is shorter than `walk`.
        let mut prefix = vec![x];
        for limit in walk.len()..=n {
            if let Some(path) = self.deepen(
                rule,
                &mut prefix,
                y,
                limit,
                (banned.as_mut_slice(), seen.as_mut_slice(), scratch),
                budget,
            )? {
                return Ok(Some(path));
            }
        }
        Ok(None)
    }

    /// Depth-first extension of the simple `prefix` to a path of at most `limit` nodes,
    /// pruned by the shortest walk that avoids the prefix. `banned` marks the prefix.
    fn deepen(
        &self,
        rule: TripleRule,
        prefix: &mut Vec<DenseNodeId>,
        y: DenseNodeId,
        limit: usize,
        (banned, seen, scratch): (&mut [bool], &mut [bool], &mut TripleWalkScratch),
        budget: &mut Budget,
    ) -> Result<Option<Vec<DenseNodeId>>, GraphError> {
        budget.spend()?;
        let v = *prefix.last().expect("the prefix starts at x");
        let pred = prefix.len().checked_sub(2).map(|at| prefix[at]);
        // The root state: `v` entered from `pred`, or `x` itself.
        let root = match pred {
            None => Ok(v),
            Some(pred) => {
                let slot = (self.index.start[v.as_usize()]..self.index.start[v.as_usize() + 1])
                    .find(|&s| self.index.slots[s].0 == pred)
                    .expect("consecutive prefix nodes are adjacent");
                Err(slot)
            }
        };
        // `v` itself may be revisited by a walk, which is then not simple.
        banned[v.as_usize()] = pred.is_none();
        let walk = self.shortest_walk(rule, root, y, banned, scratch);
        banned[v.as_usize()] = true;
        let Some(walk) = walk else {
            return Ok(None);
        };
        // The walk starts at `pred` (or at `x`), which the prefix already holds.
        let overlap = usize::from(pred.is_some()) + 1;
        if prefix.len() - overlap + walk.len() > limit {
            return Ok(None);
        }
        if is_simple(&walk, seen) {
            let mut path = prefix[..prefix.len() - overlap].to_vec();
            path.extend(walk);
            return Ok(Some(path));
        }
        for slot in self.index.start[v.as_usize()]..self.index.start[v.as_usize() + 1] {
            let (succ, at_succ) = self.index.slots[slot];
            if banned[succ.as_usize()] {
                continue;
            }
            if let (Some(pred), Err(root)) = (pred, root)
                && !self.passes(rule, (pred, v.as_usize(), succ), self.index.slots[root].1, at_succ)
            {
                continue;
            }
            prefix.push(succ);
            if succ == y {
                return Ok(Some(prefix.clone()));
            }
            banned[succ.as_usize()] = true;
            let found =
                self.deepen(rule, prefix, y, limit, (&mut *banned, &mut *seen, scratch), budget)?;
            banned[succ.as_usize()] = false;
            prefix.pop();
            if found.is_some() {
                return Ok(found);
            }
        }
        Ok(None)
    }
}

/// Whether `walk` repeats no node; `seen` is all `false` before and after.
fn is_simple(walk: &[DenseNodeId], seen: &mut [bool]) -> bool {
    let mut simple = true;
    for (at, v) in walk.iter().enumerate() {
        if seen[v.as_usize()] {
            simple = false;
            for u in &walk[..at] {
                seen[u.as_usize()] = false;
            }
            break;
        }
        seen[v.as_usize()] = true;
    }
    if simple {
        for v in walk {
            seen[v.as_usize()] = false;
        }
    }
    simple
}

impl Pag {
    /// Decide from the marks alone, without enumerating the class.
    ///
    /// A definite-status path that is active given `z` is m-connecting in every
    /// member: its colliders, non-colliders and the directed paths that open
    /// its colliders are shared by all of them. Conversely every path that is
    /// m-connecting in some member is possibly active here, so when no path is
    /// possibly active the nodes are separated in every member. [`MarkDecision::Open`]
    /// means the marks settle neither and carries a path that may be active in some member.
    ///
    /// Both questions ask for a simple path whose every interior triple passes a
    /// test local to that triple, so each is answered by [`TripleSearch`]:
    /// reachability over (predecessor, node) states, then the shortest path itself. `max_paths` and `max_len` bound only the exact search that runs
    /// when the shortest qualifying walk repeats a node.
    fn separation_from_marks(
        &self,
        x: DenseNodeId,
        y: DenseNodeId,
        z: &[DenseNodeId],
        max_paths: usize,
        max_len: usize,
    ) -> Result<MarkDecision, GraphError> {
        let search = TripleSearch::new(self, z);
        let mut budget = Budget {
            left: max_paths.saturating_mul(max_len).saturating_mul(16),
            max_paths,
            max_len,
        };
        let mut scratch = TripleWalkScratch::default();
        if let Some(path) =
            search.shortest_path(TripleRule::DefiniteActive, x, y, &mut budget, &mut scratch)?
        {
            debug_assert!(
                self.path_is_definite_status(&path) && self.path_active_on_edges(&path, z)
            );
            return Ok(MarkDecision::Connected(path));
        }
        Ok(search
            .shortest_path(TripleRule::PossiblyActive, x, y, &mut budget, &mut scratch)?
            .map_or(MarkDecision::Separated, MarkDecision::Open))
    }

    /// The simple-path enumeration [`Self::separation_from_marks`] replaced, kept as
    /// an oracle.
    #[cfg(test)]
    fn separation_from_marks_by_enumeration(
        &self,
        x: DenseNodeId,
        y: DenseNodeId,
        z: &[DenseNodeId],
        max_paths: usize,
        max_len: usize,
    ) -> Result<MarkDecision, GraphError> {
        let mut examined = 0usize;
        let mut capped = max_paths == 0 || max_len == 0;
        let mut definite_active = None;
        let mut possibly_active = None;
        let mut memo = crate::pag::DescendantMemo::default();
        let cut = self.walk_simple_paths(x, y, max_len, max_paths, |path| {
            if examined >= max_paths {
                capped = true;
                return false;
            }
            examined += 1;
            if self.path_is_definite_status(path) && self.path_active_on_edges(path, z) {
                definite_active = Some(path.to_vec());
                return false;
            }
            // A definite-status path can still be open in some member only: a
            // collider's descendants need not be definite.
            if possibly_active.is_none() && self.path_possibly_active_given(path, z, &mut memo) {
                possibly_active = Some(path.to_vec());
            }
            true
        });
        if let Some(path) = definite_active {
            return Ok(MarkDecision::Connected(path));
        }
        if capped || cut {
            return Err(GraphError::SearchBudgetExhausted { max_paths, max_len });
        }
        Ok(possibly_active.map_or(MarkDecision::Separated, MarkDecision::Open))
    }

    fn class_separation(
        &self,
        x: DenseNodeId,
        y: DenseNodeId,
        z: &[DenseNodeId],
        max_paths: usize,
        max_len: usize,
    ) -> Result<ClassSeparation, GraphError> {
        self.validate_node(x)?;
        self.validate_node(y)?;
        for &v in z {
            self.validate_node(v)?;
        }
        if x == y {
            return Ok(ClassSeparation::Connected(vec![x]));
        }
        if z.iter().any(|&v| v == x || v == y) {
            return Ok(ClassSeparation::Connected(vec![x, y]));
        }
        let possible_path = match self.separation_from_marks(x, y, z, max_paths, max_len)? {
            MarkDecision::Separated => return Ok(ClassSeparation::Separated),
            MarkDecision::Connected(path) => return Ok(ClassSeparation::Connected(path)),
            MarkDecision::Open(path) => path,
        };
        // The marks leave it open: ask every member. The audit is refused when its search
        // budget cannot enumerate and certify the whole class, and yields nothing for marks
        // no maximal ancestral graph satisfies; neither is a separation.
        let enumerated;
        let members: &[Admg] = match self.class_members() {
            ClassMembers::Refused => return Ok(ClassSeparation::Undetermined),
            ClassMembers::Cached(members) => {
                enumerated = members;
                &enumerated
            }
            ClassMembers::Uncached => {
                let Some(members) = self.build_class_members() else {
                    return Ok(ClassSeparation::Undetermined);
                };
                enumerated = members.into();
                &enumerated
            }
        };
        let mut ws = DSeparationWorkspace::default();
        let mut verdict = None;
        for member in members {
            let separated = member.is_m_separated(x, y, z, &mut ws)?;
            if *verdict.get_or_insert(separated) != separated {
                return Ok(ClassSeparation::Undetermined);
            }
        }
        Ok(match verdict {
            Some(true) => ClassSeparation::Separated,
            Some(false) => ClassSeparation::Connected(possible_path),
            None => ClassSeparation::Undetermined,
        })
    }

    /// Whether `x` and `y` are m-separated given `z` in every MAG the PAG represents,
    /// m-connected in every one, or neither.
    ///
    /// Definite-status paths decide what they can; a path that is not of
    /// definite status is never discarded — it is checked for whether any
    /// member could have it m-connecting, and if so the members are enumerated
    /// (the same audited completion the identification envelopes use).
    ///
    /// Both path questions are answered by reachability over (predecessor, node)
    /// states, in time polynomial in the graph. `max_paths` and `max_len` bound
    /// only the exact search that runs when the shortest qualifying walk repeats
    /// a node; most queries never reach it.
    ///
    /// # Errors
    ///
    /// Unknown nodes, or [`GraphError::SearchBudgetExhausted`] when that exact
    /// search ran out of budget: an unexplored path is never read as a separation.
    pub fn m_separation_status(
        &self,
        x: DenseNodeId,
        y: DenseNodeId,
        z: &[DenseNodeId],
        max_paths: usize,
        max_len: usize,
    ) -> Result<PagSeparation, GraphError> {
        Ok(match self.class_separation(x, y, z, max_paths, max_len)? {
            ClassSeparation::Separated => PagSeparation::Separated,
            ClassSeparation::Connected(_) => PagSeparation::Connected,
            ClassSeparation::Undetermined => PagSeparation::Undetermined,
        })
    }

    /// Whether `x` is m-separated from `y` given `z` in every member of the class.
    ///
    /// `Ok(true)` and `Ok(false)` are both statements about every member; see
    /// [`Self::m_separation_status`] for the three-way outcome.
    ///
    /// # Errors
    ///
    /// Unknown nodes, an exhausted search budget, or
    /// [`GraphError::SeparationUndetermined`] when the class is neither
    /// separated nor connected throughout.
    pub fn is_m_separated(
        &self,
        x: DenseNodeId,
        y: DenseNodeId,
        z: &[DenseNodeId],
        max_paths: usize,
        max_len: usize,
    ) -> Result<bool, GraphError> {
        match self.class_separation(x, y, z, max_paths, max_len)? {
            ClassSeparation::Separated => Ok(true),
            ClassSeparation::Connected(_) => Ok(false),
            ClassSeparation::Undetermined => Err(GraphError::SeparationUndetermined),
        }
    }

    /// m-separation with witness.
    ///
    /// The connecting path is a definite-status active path when one exists.
    /// When the connection was established only by enumerating the class, it
    /// is a path that is m-connecting in some member.
    ///
    /// # Errors
    ///
    /// As [`Self::is_m_separated`].
    pub fn m_separation(
        &self,
        x: DenseNodeId,
        y: DenseNodeId,
        z: &[DenseNodeId],
        max_paths: usize,
        max_len: usize,
    ) -> Result<SeparationResult, GraphError> {
        match self.class_separation(x, y, z, max_paths, max_len)? {
            ClassSeparation::Separated => Ok(SeparationResult::Separated {
                conditioning: z.to_vec(),
                certificate: SeparationCertificate { conditioning: z.to_vec() },
            }),
            ClassSeparation::Connected(path) => Ok(SeparationResult::Connected {
                active_path: path.into_iter().map(|node| PathStep { node }).collect(),
            }),
            ClassSeparation::Undetermined => Err(GraphError::SeparationUndetermined),
        }
    }
}

#[cfg(test)]
mod pag_msep_tests {
    use super::*;
    use crate::pag::Pag;

    #[test]
    fn class_separation_refreshes_packed_adjacency_after_mutation() {
        let v = DenseNodeId::from_raw;
        let mut graph = Pag::with_variables(3);
        graph.insert_directed(v(0), v(1)).unwrap();
        graph.insert_directed(v(1), v(2)).unwrap();
        assert_eq!(
            graph.m_separation_status(v(0), v(2), &[], 64, 16).unwrap(),
            PagSeparation::Connected,
        );
        let original = graph.clone();
        graph.remove_edge(v(1), v(2)).unwrap();
        assert_eq!(
            graph.m_separation_status(v(0), v(2), &[], 64, 16).unwrap(),
            PagSeparation::Separated,
        );
        graph.insert_directed(v(2), v(1)).unwrap();
        assert_eq!(
            graph.m_separation_status(v(0), v(2), &[], 64, 16).unwrap(),
            PagSeparation::Separated,
        );
        assert_eq!(
            original.m_separation_status(v(0), v(2), &[], 64, 16).unwrap(),
            PagSeparation::Connected,
        );
    }

    #[test]
    fn endpoint_in_z_is_not_m_separated() {
        let mut g = Pag::with_variables(2);
        let a = DenseNodeId::from_raw(0);
        let b = DenseNodeId::from_raw(1);
        g.insert_directed(a, b).unwrap();
        assert!(!g.is_m_separated(a, b, &[a], 32, 8).unwrap());
        assert!(!g.is_m_separated(a, b, &[b], 32, 8).unwrap());
        assert!(g.path_active_given(&[a, b], &[a]).unwrap());
    }

    #[test]
    fn collider_opens_via_descendant() {
        // X → C ← Y, C → D; Z = {D} opens the collider at C.
        let mut g = Pag::with_variables(4);
        let x = DenseNodeId::from_raw(0);
        let c = DenseNodeId::from_raw(1);
        let y = DenseNodeId::from_raw(2);
        let d = DenseNodeId::from_raw(3);
        g.insert_directed(x, c).unwrap();
        g.insert_directed(y, c).unwrap();
        g.insert_directed(c, d).unwrap();
        assert!(g.is_m_separated(x, y, &[], 32, 8).unwrap());
        assert!(!g.is_m_separated(x, y, &[c], 32, 8).unwrap());
        assert!(
            !g.is_m_separated(x, y, &[d], 32, 8).unwrap(),
            "descendant D in Z must open collider C"
        );
    }

    #[test]
    fn small_budgets_no_longer_cut_the_search_short() {
        // Long directed chain: the old enumeration needed `max_len` to cover the path.
        let mut g = Pag::with_variables(5);
        for i in 0..4 {
            g.insert_directed(DenseNodeId::from_raw(i), DenseNodeId::from_raw(i + 1)).unwrap();
        }
        let x = DenseNodeId::from_raw(0);
        let y = DenseNodeId::from_raw(4);
        assert!(!g.is_m_separated(x, y, &[], 32, 8).unwrap());
        assert!(!g.is_m_separated(x, y, &[], 32, 2).unwrap());
        assert!(!g.is_m_separated(x, y, &[], 0, 0).unwrap());
        assert!(g.is_m_separated(x, y, &[DenseNodeId::from_raw(2)], 0, 0).unwrap());
        let SeparationResult::Connected { active_path } = g.m_separation(x, y, &[], 0, 0).unwrap()
        else {
            panic!("the chain connects its ends");
        };
        assert_eq!(active_path.len(), 5);
    }

    #[test]
    fn unshielded_circle_chain_is_connected_in_every_member() {
        // X o-o B o-o Y, X and Y not adjacent: B is a non-collider in every MAG
        // of the class, so X and Y are m-connected given the empty set.
        let mut g = Pag::with_variables(3);
        let x = DenseNodeId::from_raw(0);
        let b = DenseNodeId::from_raw(1);
        let y = DenseNodeId::from_raw(2);
        g.insert_circle_circle(x, b).unwrap();
        g.insert_circle_circle(b, y).unwrap();
        assert!(!g.is_m_separated(x, y, &[], 32, 6).unwrap());
        assert!(g.is_m_separated(x, y, &[b], 32, 6).unwrap());
        let search = g.definite_status_paths(x, y, 32, 6).unwrap();
        assert_eq!(search.paths.len(), 1, "an unshielded circle triple is a definite non-collider");
    }

    #[test]
    fn conflict_marks_are_unknown_not_absent() {
        // X -> B x-x Y: the conflict leaves B's status open, so the path is
        // neither discarded (separated) nor asserted (connected).
        let mut g = Pag::with_variables(3);
        let x = DenseNodeId::from_raw(0);
        let b = DenseNodeId::from_raw(1);
        let y = DenseNodeId::from_raw(2);
        g.insert_directed(x, b).unwrap();
        g.insert_circle_circle(b, y).unwrap();
        g.mark_conflict(b, y).unwrap();
        assert_eq!(g.m_separation_status(x, y, &[], 32, 6).unwrap(), PagSeparation::Undetermined);
        assert!(matches!(
            g.is_m_separated(x, y, &[], 32, 6),
            Err(GraphError::SeparationUndetermined)
        ));
    }

    fn mark(code: usize) -> crate::types::Endpoint {
        [
            crate::types::Endpoint::Tail,
            crate::types::Endpoint::Arrow,
            crate::types::Endpoint::Circle,
        ][code]
    }

    /// Graph number `index` over `n` nodes: each pair is absent or carries one of
    /// the eight mark pairs other than tail–tail. `None` when the marks close a
    /// directed cycle, which a `Pag` refuses to hold.
    fn marked_graph(n: u32, mut index: u64) -> Option<Pag> {
        let mut g = Pag::with_variables(n);
        for a in 0..n {
            for b in (a + 1)..n {
                let code = usize::try_from(index % 9).unwrap();
                index /= 9;
                if code > 0 {
                    let mut edge = crate::types::MarkedEdge::directed(
                        DenseNodeId::from_raw(a),
                        DenseNodeId::from_raw(b),
                    );
                    edge.at_a = mark(code / 3);
                    edge.at_b = mark(code % 3);
                    g.insert_marked(edge).ok()?;
                }
            }
        }
        Some(g)
    }

    #[derive(Debug, Default)]
    struct Tally {
        graphs_with_members: u64,
        queries: u64,
        marks_separated: u64,
        marks_connected: u64,
        settled_by_members: u64,
        undetermined: u64,
    }

    /// Compare every answer with m-separation in each enumerated member MAG.
    fn check_against_members(g: &Pag, tally: &mut Tally) {
        let n = g.node_count();
        let members: Vec<Admg> = crate::completion::CompletionSampler::new(g.clone(), usize::MAX)
            .unwrap()
            .map(|m| crate::completion::as_admg(&m.graph))
            .collect();
        if members.is_empty() {
            return;
        }
        tally.graphs_with_members += 1;
        let mut ws = DSeparationWorkspace::default();
        let node = DenseNodeId::from_index;
        for x in 0..n {
            for y in (x + 1)..n {
                let others: Vec<usize> = (0..n).filter(|&k| k != x && k != y).collect();
                for mask in 0..(1usize << others.len()) {
                    let z: Vec<DenseNodeId> = others
                        .iter()
                        .enumerate()
                        .filter(|(bit, _)| (mask >> bit) & 1 == 1)
                        .map(|(_, &k)| node(k))
                        .collect();
                    let separated_in: Vec<bool> = members
                        .iter()
                        .map(|m| m.is_m_separated(node(x), node(y), &z, &mut ws).unwrap())
                        .collect();
                    let all = separated_in.iter().all(|&s| s);
                    let nowhere = separated_in.iter().all(|&s| !s);
                    tally.queries += 1;

                    let from_marks =
                        g.separation_from_marks(node(x), node(y), &z, 100_000, n).unwrap();
                    match from_marks {
                        MarkDecision::Separated => {
                            assert!(all, "marks certify a separation some member lacks: {g:?}");
                            tally.marks_separated += 1;
                        }
                        MarkDecision::Connected(_) => {
                            assert!(nowhere, "marks certify a connection some member lacks: {g:?}");
                            tally.marks_connected += 1;
                        }
                        MarkDecision::Open(_) => tally.settled_by_members += 1,
                    }
                    let expected = if all {
                        PagSeparation::Separated
                    } else if nowhere {
                        PagSeparation::Connected
                    } else {
                        tally.undetermined += 1;
                        PagSeparation::Undetermined
                    };
                    assert_eq!(
                        g.m_separation_status(node(x), node(y), &z, 100_000, n).unwrap(),
                        expected,
                        "x={x} y={y} z={z:?} on {g:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn class_wide_answers_match_every_member_on_small_graphs() {
        let mut tally = Tally::default();
        for index in 0..9u64.pow(3) {
            if let Some(g) = marked_graph(3, index) {
                check_against_members(&g, &mut tally);
            }
        }
        // Four nodes: a fixed-stride sample of the 9^6 mark assignments.
        for index in (0..9u64.pow(6)).step_by(211) {
            if let Some(g) = marked_graph(4, index) {
                check_against_members(&g, &mut tally);
            }
        }
        // Five nodes: sparser still; longer paths and shielded circle triples.
        for index in (0..9u64.pow(10)).step_by(1_743_391) {
            if let Some(g) = marked_graph(5, index) {
                check_against_members(&g, &mut tally);
            }
        }
        eprintln!("{tally:?}");
        assert!(tally.graphs_with_members > 300, "{tally:?}");
        assert!(tally.marks_separated > 0 && tally.marks_connected > 0, "{tally:?}");
        assert!(tally.settled_by_members > 0, "{tally:?}");
    }

    /// Graph over `n` nodes from one code per node pair: 0 is no edge, and `1 + 4·i + j`
    /// puts mark `i` at the lower node and mark `j` at the higher one, over tail, arrow,
    /// circle and conflict. `None` when the marks close a directed cycle.
    fn graph_with_conflicts(n: u32, codes: impl IntoIterator<Item = usize>) -> Option<Pag> {
        let all = [
            crate::types::Endpoint::Tail,
            crate::types::Endpoint::Arrow,
            crate::types::Endpoint::Circle,
            crate::types::Endpoint::Conflict,
        ];
        let mut g = Pag::with_variables(n);
        let mut codes = codes.into_iter();
        for a in 0..n {
            for b in (a + 1)..n {
                let code = codes.next().unwrap();
                if code > 0 {
                    let mut edge = crate::types::MarkedEdge::directed(
                        DenseNodeId::from_raw(a),
                        DenseNodeId::from_raw(b),
                    );
                    edge.at_a = all[(code - 1) / 4];
                    edge.at_b = all[(code - 1) % 4];
                    g.insert_marked(edge).ok()?;
                }
            }
        }
        Some(g)
    }

    fn assert_is_simple_path(g: &Pag, path: &[DenseNodeId], x: DenseNodeId, y: DenseNodeId) {
        assert_eq!((path.first(), path.last()), (Some(&x), Some(&y)), "{path:?} on {g:?}");
        let mut nodes = path.to_vec();
        nodes.sort_unstable();
        nodes.dedup();
        assert_eq!(nodes.len(), path.len(), "{path:?} repeats a node on {g:?}");
        assert!(path.windows(2).all(|w| g.has_edge(w[0], w[1])), "{path:?} on {g:?}");
    }

    /// Every query on `g`, both directions and every conditioning set, against the
    /// simple-path enumeration: the same decision, and a witness that is a simple path
    /// passing the enumeration's own path checks, no longer than the one it found.
    fn assert_matches_the_enumeration(g: &Pag, ordered: bool) -> u64 {
        let n = g.node_count();
        let node = DenseNodeId::from_index;
        let mut queries = 0;
        for x in 0..n {
            for y in 0..n {
                if x == y || (!ordered && y < x) {
                    continue;
                }
                let others: Vec<usize> = (0..n).filter(|&k| k != x && k != y).collect();
                for mask in 0..(1usize << others.len()) {
                    let z: Vec<DenseNodeId> = others
                        .iter()
                        .enumerate()
                        .filter(|(bit, _)| (mask >> bit) & 1 == 1)
                        .map(|(_, &k)| node(k))
                        .collect();
                    let (x, y) = (node(x), node(y));
                    let want = g
                        .separation_from_marks_by_enumeration(x, y, &z, usize::MAX >> 8, n)
                        .unwrap();
                    let got = g.separation_from_marks(x, y, &z, 1 << 20, n).unwrap();
                    queries += 1;
                    match (want, got) {
                        (MarkDecision::Separated, MarkDecision::Separated) => {}
                        (MarkDecision::Connected(old), MarkDecision::Connected(new)) => {
                            assert_is_simple_path(g, &new, x, y);
                            assert!(
                                g.path_is_definite_status(&new) && g.path_active_on_edges(&new, &z),
                                "{new:?} given {z:?} on {g:?}"
                            );
                            assert!(new.len() <= old.len(), "{new:?} longer than {old:?}");
                        }
                        (MarkDecision::Open(old), MarkDecision::Open(new)) => {
                            assert_is_simple_path(g, &new, x, y);
                            let mut memo = crate::pag::DescendantMemo::default();
                            assert!(
                                g.path_possibly_active_given(&new, &z, &mut memo),
                                "{new:?} given {z:?} on {g:?}"
                            );
                            assert!(new.len() <= old.len(), "{new:?} longer than {old:?}");
                        }
                        (want, got) => panic!(
                            "x={x:?} y={y:?} z={z:?}: enumeration {} but reachability {} on {g:?}",
                            want.kind(),
                            got.kind()
                        ),
                    }
                }
            }
        }
        queries
    }

    impl MarkDecision {
        fn kind(&self) -> &'static str {
            match self {
                MarkDecision::Separated => "separated",
                MarkDecision::Connected(_) => "connected",
                MarkDecision::Open(_) => "open",
            }
        }
    }

    #[test]
    fn reachability_decides_as_the_enumeration_on_every_three_node_graph() {
        // Every mark pair on every node pair, tail–tail and conflict marks included.
        let mut queries = 0;
        for index in 0..17usize.pow(3) {
            let codes = (0..3).map(|k| index / 17usize.pow(k) % 17);
            if let Some(g) = graph_with_conflicts(3, codes) {
                queries += assert_matches_the_enumeration(&g, true);
            }
        }
        assert!(queries > 20_000, "{queries}");
    }

    #[test]
    fn reachability_decides_as_the_enumeration_on_every_four_node_graph() {
        let mut queries = 0;
        for index in 0..9u64.pow(6) {
            if let Some(g) = marked_graph(4, index) {
                queries += assert_matches_the_enumeration(&g, false);
            }
        }
        assert!(queries > 5_000_000, "{queries}");
    }

    #[test]
    fn reachability_decides_as_the_enumeration_on_random_five_and_six_node_graphs() {
        // splitmix64: graphs dense enough that the shortest qualifying walk sometimes
        // repeats a node, which sends the query to the exact search.
        let mut state = 0x5eed_u64;
        let mut next = move || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut v = state;
            v = (v ^ (v >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            v = (v ^ (v >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            usize::try_from((v ^ (v >> 31)) % 1_000_003).unwrap()
        };
        let mut graphs = 0;
        for (n, count) in [(5u32, 3_000), (6, 600)] {
            let pairs = usize::try_from(n * (n - 1) / 2).unwrap();
            for _ in 0..count {
                let codes: Vec<usize> = (0..pairs)
                    .map(|_| if next() % 100 < 55 { 1 + next() % 16 } else { 0 })
                    .collect();
                if let Some(g) = graph_with_conflicts(n, codes) {
                    assert_matches_the_enumeration(&g, true);
                    graphs += 1;
                }
            }
        }
        assert!(graphs > 1_000, "{graphs}");
    }

    #[test]
    fn a_walk_through_a_shielded_triple_is_not_a_definite_status_path() {
        // 3 → 4 o-o 2 o-o 0 with 0 ↔ 4: the triple 4, 2, 0 is shielded, so no
        // definite-status path joins 3 and 0. The walk 3 → 4 o-o 2 ← 1 → 5 → 2 o-o 0
        // passes every triple test but enters 2 twice; it must not count.
        let mut g = Pag::with_variables(6);
        let v = DenseNodeId::from_raw;
        g.insert_circle_circle(v(0), v(2)).unwrap();
        g.insert_bidirected(v(0), v(4)).unwrap();
        g.insert_directed(v(1), v(2)).unwrap();
        g.insert_directed(v(1), v(5)).unwrap();
        g.insert_circle_circle(v(2), v(4)).unwrap();
        g.insert_directed(v(5), v(2)).unwrap();
        g.insert_directed(v(3), v(4)).unwrap();
        let search = TripleSearch::new(&g, &[]);
        let mut banned = vec![false; 6];
        banned[3] = true;
        let walk = search
            .shortest_walk(
                TripleRule::DefiniteActive,
                Ok(v(3)),
                v(0),
                &banned,
                &mut TripleWalkScratch::default(),
            )
            .unwrap();
        assert!(walk.len() > 6, "the only qualifying walk repeats a node: {walk:?}");
        assert!(matches!(
            g.separation_from_marks(v(3), v(0), &[], 1, 1).unwrap(),
            MarkDecision::Open(_)
        ));
        assert_matches_the_enumeration(&g, true);
    }
}
