//! Packed directed-edge set of one graph-posterior atom.
//!
//! Bit `edge_bit(n, from, to)` of the set is the edge `from → to`. The bit layout is the one
//! the single-`u64` adjacency used, so a graph on at most eight nodes occupies word 0 only and
//! that word is the earlier encoding unchanged: [`AdjacencyMask::from_word`] is the decoder for
//! a stored `u64`.
//!
//! The set grows with the graph. Up to four words (a graph on at most sixteen
//! nodes) live inline with no allocation; a wider set is held on the heap, trimmed of its
//! trailing zero words, so the representation of a set is unique and equality, ordering and
//! hashing are those of the bit set. The only bound on the node count is that an edge bit must
//! be addressable as a `u32` ([`edge_bits_fit`]).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

pub use antecedent_core::adjacency_mask::{AdjacencyMask, LagMask, edge_bits_fit};
use antecedent_graph::{Admg, Cpdag, Dag, DenseNodeId, Endpoint, Pag};

use crate::error::DiscoveryError;
use crate::graph_posterior::edge_bit;

// Edge-level access and conversion to and from the graph types, for any node count whose edge
// bits are addressable (see [`edge_bits_fit`]). The single-word functions of the same names in
// `graph_posterior` and at the crate root are the earlier `u64` API and cover graphs on at most
// eight nodes.

/// Whether bit `from → to` is set.
#[must_use]
pub fn has_edge(mask: impl Into<AdjacencyMask>, n: usize, from: usize, to: usize) -> bool {
    mask.into().has_edge(n, from, to)
}

/// Set or clear directed edge `from → to`.
#[must_use]
pub fn set_edge(
    mask: impl Into<AdjacencyMask>,
    n: usize,
    from: usize,
    to: usize,
    present: bool,
) -> AdjacencyMask {
    mask.into().with_bit(edge_bit(n, from, to), present)
}

/// Parent set of `node` under `mask` as a bitset over the nodes (bit `p` is `p → node`).
#[must_use]
pub(crate) fn parent_bits(mask: &AdjacencyMask, n: usize, node: usize) -> AdjacencyMask {
    debug_assert!(node < n);
    let mut parents = AdjacencyMask::EMPTY;
    for p in (0..n).filter(|&p| p != node && mask.bit(edge_bit(n, p, node))) {
        parents.set_bit(crate::indexing::dense_u32(p), true);
    }
    parents
}

/// Parent indices of `node` under `mask`, in increasing parent index.
#[must_use]
pub fn parents_of(mask: impl Into<AdjacencyMask>, n: usize, node: usize) -> Vec<u32> {
    let mut pa = Vec::new();
    fill_parents(&mask.into(), n, node, &mut pa);
    pa
}

/// Write parent indices of `node` into `parents`, reusing its allocation.
pub(crate) fn fill_parents(mask: &AdjacencyMask, n: usize, node: usize, parents: &mut Vec<u32>) {
    parents.clear();
    for p in 0..n {
        if p != node && mask.has_edge(n, p, node) {
            parents.push(crate::indexing::dense_u32(p));
        }
    }
}

/// Whether a directed path of `mask` runs from `from` to `to` (`from == to` counts).
///
/// A one-edge move checks acyclicity with this: adding `a → b` to a DAG closes a cycle exactly
/// when `b` already reaches `a`, so the whole-graph peel is not needed. The search keeps its
/// visited set in node bitsets and stops at `to`.
pub(crate) fn reaches(mask: &AdjacencyMask, n: usize, from: usize, to: usize) -> bool {
    if from == to {
        return true;
    }
    let mut seen = AdjacencyMask::EMPTY;
    let mut expanded = AdjacencyMask::EMPTY;
    seen.set_bit(crate::indexing::dense_u32(from), true);
    loop {
        let Some(x) = seen.difference(&expanded).set_bits().next() else {
            return false;
        };
        expanded.set_bit(x, true);
        let x = x as usize;
        for child in (0..n).filter(|&c| c != x && mask.has_edge(n, x, c)) {
            if child == to {
                return true;
            }
            seen.set_bit(crate::indexing::dense_u32(child), true);
        }
    }
}

/// Whether `mask` encodes a DAG on `n` nodes.
///
/// A Kahn peel over the set edges, `O(n + edges)`.
#[must_use]
pub fn mask_is_dag(mask: impl Into<AdjacencyMask>, n: usize) -> bool {
    let mask = mask.into();
    let edges: Vec<(usize, usize)> = mask.edges(n).collect();
    // `edges` is ordered by tail, so the children of a node are one contiguous run.
    let mut start = vec![0usize; n + 1];
    let mut in_degree = vec![0usize; n];
    for &(from, to) in &edges {
        start[from + 1] += 1;
        in_degree[to] += 1;
    }
    for node in 0..n {
        start[node + 1] += start[node];
    }
    let mut ready: Vec<usize> = (0..n).filter(|&node| in_degree[node] == 0).collect();
    let mut peeled = 0usize;
    while let Some(node) = ready.pop() {
        peeled += 1;
        for &(_, child) in &edges[start[node]..start[node + 1]] {
            in_degree[child] -= 1;
            if in_degree[child] == 0 {
                ready.push(child);
            }
        }
    }
    peeled == n
}

/// Build a [`Dag`] from a packed adjacency set.
///
/// # Errors
///
/// When `mask` is not a DAG on `n_vars` nodes, or `n_vars` exceeds packing capacity.
pub fn dag_from_adjacency_mask(
    mask: impl Into<AdjacencyMask>,
    n_vars: usize,
) -> Result<Dag, DiscoveryError> {
    let mask = mask.into();
    require_mask_capacity(n_vars, "dag_from_adjacency_mask")?;
    if !mask_is_dag(&mask, n_vars) {
        let refusal = antecedent_graph::error::CyclicDagRefusal::condensation(
            antecedent_graph::error::DagOperation::DagProjection,
        );
        return Err(DiscoveryError::data_msg(format!(
            "adjacency mask {mask:#x} is not a DAG on {n_vars} nodes; {refusal}. The mask was \
             not passed to Dag::insert_directed"
        )));
    }
    let n_u32 = u32::try_from(n_vars)
        .map_err(|_| DiscoveryError::data_msg("n_vars too large for DenseNodeId"))?;
    let mut dag = Dag::with_variables(n_u32);
    for i in 0..n_vars {
        for j in 0..n_vars {
            if i != j && mask.has_edge(n_vars, i, j) {
                dag.insert_directed(
                    DenseNodeId::from_raw(crate::indexing::dense_u32(i)),
                    DenseNodeId::from_raw(crate::indexing::dense_u32(j)),
                )?;
            }
        }
    }
    Ok(dag)
}

fn require_mask_capacity(n_vars: usize, what: &str) -> Result<(), DiscoveryError> {
    if n_vars == 0 {
        return Err(DiscoveryError::data_msg(format!("{what}: n_vars must be > 0")));
    }
    if !edge_bits_fit(n_vars) {
        return Err(DiscoveryError::data_msg(format!(
            "{what}: n_vars={n_vars} has more edge bits than a u32 bit index addresses"
        )));
    }
    Ok(())
}

/// Build a [`Cpdag`] from a packed adjacency set.
///
/// Both directed bits of an unordered pair encode an undirected edge.
///
/// # Errors
///
/// Packing overflow, or an insert the CPDAG rejects.
pub fn cpdag_from_adjacency_mask(
    mask: impl Into<AdjacencyMask>,
    n_vars: usize,
) -> Result<Cpdag, DiscoveryError> {
    let mask = mask.into();
    require_mask_capacity(n_vars, "cpdag_from_adjacency_mask")?;
    let n_u32 = u32::try_from(n_vars)
        .map_err(|_| DiscoveryError::data_msg("n_vars too large for DenseNodeId"))?;
    let mut cpdag = Cpdag::with_variables(n_u32);
    for i in 0..n_vars {
        for j in (i + 1)..n_vars {
            let ij = mask.has_edge(n_vars, i, j);
            let ji = mask.has_edge(n_vars, j, i);
            let a = DenseNodeId::from_raw(crate::indexing::dense_u32(i));
            let b = DenseNodeId::from_raw(crate::indexing::dense_u32(j));
            if ij && ji {
                cpdag.insert_undirected(a, b)?;
            } else if ij {
                cpdag.insert_directed(a, b)?;
            } else if ji {
                cpdag.insert_directed(b, a)?;
            }
        }
    }
    Ok(cpdag)
}

/// Pack a [`Cpdag`] into a directed-edge set (undirected = both bits).
///
/// # Errors
///
/// Packing overflow.
pub fn adjacency_mask_from_cpdag(cpdag: &Cpdag) -> Result<AdjacencyMask, DiscoveryError> {
    let n_vars = cpdag.node_count();
    require_mask_capacity(n_vars, "adjacency_mask_from_cpdag")?;
    let mut mask = AdjacencyMask::EMPTY;
    for edge in cpdag.edges() {
        let i = edge.a.as_usize();
        let j = edge.b.as_usize();
        if edge.is_undirected() {
            mask.set_edge(n_vars, i, j, true);
            mask.set_edge(n_vars, j, i, true);
        } else if edge.at_a == Endpoint::Tail && edge.at_b == Endpoint::Arrow {
            mask.set_edge(n_vars, i, j, true);
        } else if edge.at_a == Endpoint::Arrow && edge.at_b == Endpoint::Tail {
            mask.set_edge(n_vars, j, i, true);
        }
    }
    Ok(mask)
}

/// Build a [`Pag`] from packed adjacency and optional circle-endpoint sets.
///
/// Both directed bits encode a bidirected edge when neither end is circled.
/// A circle bit on `(from, to)` marks the `from` endpoint as a circle.
///
/// # Errors
///
/// Packing overflow, or an insert the PAG rejects.
pub fn pag_from_adjacency_mask(
    mask: impl Into<AdjacencyMask>,
    mark_mask: impl Into<AdjacencyMask>,
    n_vars: usize,
) -> Result<Pag, DiscoveryError> {
    let (mask, mark_mask) = (mask.into(), mark_mask.into());
    require_mask_capacity(n_vars, "pag_from_adjacency_mask")?;
    let n_u32 = u32::try_from(n_vars)
        .map_err(|_| DiscoveryError::data_msg("n_vars too large for DenseNodeId"))?;
    let mut pag = Pag::with_variables(n_u32);
    for i in 0..n_vars {
        for j in (i + 1)..n_vars {
            let ij = mask.has_edge(n_vars, i, j);
            let ji = mask.has_edge(n_vars, j, i);
            if !ij && !ji {
                continue;
            }
            let a = DenseNodeId::from_raw(crate::indexing::dense_u32(i));
            let b = DenseNodeId::from_raw(crate::indexing::dense_u32(j));
            let circle_a = mark_mask.has_edge(n_vars, i, j);
            let circle_b = mark_mask.has_edge(n_vars, j, i);
            if ij && ji {
                if circle_a && circle_b {
                    pag.insert_circle_circle(a, b)?;
                } else if !circle_a && !circle_b {
                    pag.insert_bidirected(a, b)?;
                } else if circle_a {
                    pag.insert_circle_arrow(a, b)?;
                } else {
                    pag.insert_circle_arrow(b, a)?;
                }
            } else if ij {
                if circle_a {
                    pag.insert_circle_arrow(a, b)?;
                } else {
                    pag.insert_directed(a, b)?;
                }
            } else if circle_b {
                pag.insert_circle_arrow(b, a)?;
            } else {
                pag.insert_directed(b, a)?;
            }
        }
    }
    Ok(pag)
}

/// Pack a [`Pag`] into adjacency and circle-endpoint sets.
///
/// # Errors
///
/// Packing overflow.
pub fn adjacency_masks_from_pag(
    pag: &Pag,
) -> Result<(AdjacencyMask, AdjacencyMask), DiscoveryError> {
    let n_vars = pag.node_count();
    require_mask_capacity(n_vars, "adjacency_masks_from_pag")?;
    let mut adj = AdjacencyMask::EMPTY;
    let mut marks = AdjacencyMask::EMPTY;
    for i in 0..n_vars {
        for j in (i + 1)..n_vars {
            let a = DenseNodeId::from_raw(crate::indexing::dense_u32(i));
            let b = DenseNodeId::from_raw(crate::indexing::dense_u32(j));
            let Some(edge) = pag.edge_between(a, b) else {
                continue;
            };
            let (at_i, at_j) = if edge.a.as_usize() == i {
                (edge.at_a, edge.at_b)
            } else {
                (edge.at_b, edge.at_a)
            };
            match (at_i, at_j) {
                (Endpoint::Tail, Endpoint::Arrow) => {
                    adj.set_edge(n_vars, i, j, true);
                }
                (Endpoint::Arrow, Endpoint::Tail) => {
                    adj.set_edge(n_vars, j, i, true);
                }
                (Endpoint::Arrow, Endpoint::Arrow) => {
                    adj.set_edge(n_vars, i, j, true);
                    adj.set_edge(n_vars, j, i, true);
                }
                (Endpoint::Circle, Endpoint::Arrow) => {
                    adj.set_edge(n_vars, i, j, true);
                    marks.set_edge(n_vars, i, j, true);
                }
                (Endpoint::Arrow, Endpoint::Circle) => {
                    adj.set_edge(n_vars, j, i, true);
                    marks.set_edge(n_vars, j, i, true);
                }
                (Endpoint::Circle, Endpoint::Circle) => {
                    adj.set_edge(n_vars, i, j, true);
                    adj.set_edge(n_vars, j, i, true);
                    marks.set_edge(n_vars, i, j, true);
                    marks.set_edge(n_vars, j, i, true);
                }
                (Endpoint::Tail, Endpoint::Circle) | (Endpoint::Circle, Endpoint::Tail) => {
                    return Err(DiscoveryError::unsupported(
                        "PAG packing cannot represent a tail-circle edge; refusing to change its endpoints",
                    ));
                }
                (Endpoint::Tail, Endpoint::Tail) => {
                    return Err(DiscoveryError::unsupported(
                        "PAG packing cannot represent a tail-tail edge; refusing to drop it",
                    ));
                }
                (Endpoint::Conflict, _) | (_, Endpoint::Conflict) => {
                    return Err(DiscoveryError::unsupported(
                        "PAG packing cannot represent a conflict endpoint; refusing to drop it",
                    ));
                }
            }
        }
    }
    Ok((adj, marks))
}

/// Build an [`Admg`] from a packed adjacency set.
///
/// Both directed bits of an unordered pair encode a bidirected edge. A single
/// directed bit encodes a directed edge. Circle marks are ignored: this is
/// ADMG semantics, not PAG.
///
/// A pair that is both directed and bidirected cannot be packed into one
/// bitmask (same limitation as PAG packing). Front-door `T→M→Y` with `T↔Y`
/// packs cleanly because the bidirected pair is not also directed.
///
/// # Errors
///
/// Packing overflow, a directed cycle, or an insert the ADMG rejects.
pub fn admg_from_adjacency_mask(
    mask: impl Into<AdjacencyMask>,
    n_vars: usize,
) -> Result<Admg, DiscoveryError> {
    let mask = mask.into();
    require_mask_capacity(n_vars, "admg_from_adjacency_mask")?;
    let n_u32 = u32::try_from(n_vars)
        .map_err(|_| DiscoveryError::data_msg("n_vars too large for DenseNodeId"))?;
    let mut admg = Admg::with_variables(n_u32);
    for i in 0..n_vars {
        for j in (i + 1)..n_vars {
            let ij = mask.has_edge(n_vars, i, j);
            let ji = mask.has_edge(n_vars, j, i);
            if !ij && !ji {
                continue;
            }
            let a = DenseNodeId::from_raw(crate::indexing::dense_u32(i));
            let b = DenseNodeId::from_raw(crate::indexing::dense_u32(j));
            if ij && ji {
                admg.insert_bidirected(a, b)?;
            } else if ij {
                admg.insert_directed(a, b)?;
            } else {
                admg.insert_directed(b, a)?;
            }
        }
    }
    Ok(admg)
}

/// Pack an [`Admg`] into a directed-edge set (bidirected = both bits).
///
/// # Errors
///
/// Packing overflow, or a bow (a directed and bidirected edge on the same pair).
/// Bow-free ADMGs round-trip through this representation; use an explicit ADMG
/// rather than a packed posterior atom when a bow must be retained.
pub fn adjacency_mask_from_admg(admg: &Admg) -> Result<AdjacencyMask, DiscoveryError> {
    let n_vars = admg.node_count();
    require_mask_capacity(n_vars, "adjacency_mask_from_admg")?;
    let mut mask = AdjacencyMask::EMPTY;
    for i in 0..n_vars {
        let from = DenseNodeId::from_raw(crate::indexing::dense_u32(i));
        for &to in admg.children(from) {
            if admg.bidirected_neighbors(from).contains(&to) {
                return Err(DiscoveryError::unsupported(
                    "ADMG posterior adjacency encoding cannot represent a bow (directed and bidirected edges on the same pair); use an explicit ADMG graph",
                ));
            }
            mask.set_edge(n_vars, i, to.as_usize(), true);
        }
        for &nbr in admg.bidirected_neighbors(from) {
            let j = nbr.as_usize();
            if i < j {
                mask.set_edge(n_vars, i, j, true);
                mask.set_edge(n_vars, j, i, true);
            }
        }
    }
    Ok(mask)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pag_packing_preserves_every_representable_endpoint_pair_and_refuses_the_rest() {
        use antecedent_graph::{MarkedEdge, MiddleMark};
        let a = DenseNodeId::from_raw(0);
        let b = DenseNodeId::from_raw(1);
        let endpoints = [Endpoint::Tail, Endpoint::Arrow, Endpoint::Circle, Endpoint::Conflict];
        for at_a in endpoints {
            for at_b in endpoints {
                let mut graph = Pag::with_variables(2);
                graph
                    .insert_marked(MarkedEdge { a, b, at_a, at_b, middle: MiddleMark::Empty })
                    .unwrap();
                let packed = adjacency_masks_from_pag(&graph);
                if matches!(at_a, Endpoint::Conflict)
                    || matches!(at_b, Endpoint::Conflict)
                    || matches!(
                        (at_a, at_b),
                        (Endpoint::Tail | Endpoint::Circle, Endpoint::Tail)
                            | (Endpoint::Tail, Endpoint::Circle)
                    )
                {
                    assert!(
                        matches!(packed, Err(DiscoveryError::Unsupported { .. })),
                        "unsupported endpoints {at_a:?}/{at_b:?} must be refused"
                    );
                } else {
                    let (adjacency, marks) = packed.unwrap();
                    let restored = pag_from_adjacency_mask(adjacency, marks, 2).unwrap();
                    let edge = restored.edge_between(a, b).unwrap();
                    let actual =
                        if edge.a == a { (edge.at_a, edge.at_b) } else { (edge.at_b, edge.at_a) };
                    assert_eq!(actual, (at_a, at_b));
                }
            }
        }
    }

    #[test]
    fn bow_free_admg_round_trips_without_losing_any_edge() {
        let mut graph = Admg::with_variables(3);
        let [t, m, y] = [0, 1, 2].map(DenseNodeId::from_raw);
        graph.insert_directed(t, m).unwrap();
        graph.insert_directed(m, y).unwrap();
        graph.insert_bidirected(t, y).unwrap();
        let mask = adjacency_mask_from_admg(&graph).unwrap();
        let decoded = admg_from_adjacency_mask(&mask, 3).unwrap();
        for node in [t, m, y] {
            assert_eq!(graph.children(node), decoded.children(node));
            assert_eq!(graph.bidirected_neighbors(node), decoded.bidirected_neighbors(node));
        }
        assert_eq!(adjacency_mask_from_admg(&decoded).unwrap(), mask);
    }

    #[test]
    fn bows_are_rejected_in_either_directed_orientation() {
        let [a, b] = [0, 1].map(DenseNodeId::from_raw);
        for (from, to) in [(a, b), (b, a)] {
            let mut graph = Admg::with_variables(2);
            graph.insert_directed(from, to).unwrap();
            graph.insert_bidirected(a, b).unwrap();
            assert!(matches!(
                adjacency_mask_from_admg(&graph),
                Err(DiscoveryError::Unsupported { message }) if message.contains("bow")
            ));
            assert!(matches!(
                crate::graph_posterior::adjacency_mask_from_admg(&graph),
                Err(DiscoveryError::Unsupported { message }) if message.contains("bow")
            ));
        }
    }

    #[test]
    fn single_word_set_is_the_earlier_encoding() {
        let mask = AdjacencyMask::from_word(0b1010_0110);
        assert_eq!(mask.to_word(), Some(0b1010_0110));
        assert_eq!(mask.key(), 0b1010_0110);
        assert_eq!(mask, 0b1010_0110_u64);
        assert!(mask.bit(1) && mask.bit(2) && !mask.bit(0));
    }

    #[test]
    fn bits_past_word_zero_round_trip_and_leave_the_single_word_form() {
        let mask = AdjacencyMask::EMPTY.with_bit(3, true).with_bit(70, true).with_bit(239, true);
        assert!(mask.bit(3) && mask.bit(70) && mask.bit(239));
        assert!(!mask.bit(71) && !mask.bit(240));
        assert_eq!(mask.to_word(), None);
        assert_eq!(mask.to_le_bytes().len(), 32, "a sixteen-node set keeps its 32-byte wire form");
        assert_eq!(AdjacencyMask::from_le_bytes(&mask.to_le_bytes()), mask);
        let cleared = mask.clone().with_bit(70, false).with_bit(239, false);
        assert_eq!(cleared.to_word(), Some(1 << 3));
        assert_eq!(
            format!("{mask:#x}"),
            format!("0x{:x}{:016x}{:016x}{:016x}", 1u64 << 47, 0, 1u64 << 6, 8)
        );
    }

    #[test]
    fn a_set_grows_past_the_inline_words_and_shrinks_back() {
        let wide =
            AdjacencyMask::EMPTY.with_bit(5, true).with_bit(1000, true).with_bit(40_000, true);
        assert!(wide.bit(5) && wide.bit(1000) && wide.bit(40_000));
        assert!(!wide.bit(999) && !wide.bit(40_001) && !wide.bit(1_000_000));
        assert_eq!(wide.count_ones(), 3);
        assert_eq!(wide.set_bits().collect::<Vec<_>>(), vec![5, 1000, 40_000]);
        let bytes = wide.to_le_bytes();
        assert_eq!(bytes.len(), (40_000 / 64 + 1) * 8);
        assert_eq!(AdjacencyMask::from_le_bytes(&bytes), wide);
        let shrunk = wide.clone().with_bit(40_000, false).with_bit(1000, false);
        assert_eq!(shrunk, AdjacencyMask::EMPTY.with_bit(5, true));
        assert_eq!(shrunk.to_le_bytes().len(), 32);
        assert_eq!(wide.with_bit(7, false).with_bit(40_000, true).count_ones(), 3);
    }

    #[test]
    fn equal_sets_hash_and_order_alike_whatever_their_history() {
        let built = AdjacencyMask::EMPTY.with_bit(900, true).with_bit(2, true);
        let reached =
            AdjacencyMask::from_words(&[4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1 << 4])
                .with_bit(2, false)
                .with_bit(2, true);
        assert_eq!(built, reached);
        assert_eq!(built.key(), reached.key());
        assert_eq!(built.cmp(&reached), std::cmp::Ordering::Equal);
        assert!(AdjacencyMask::from_word(7) < AdjacencyMask::from_word(8));
    }

    #[test]
    fn equal_sets_share_key_and_order_while_different_sets_get_different_keys() {
        let built = AdjacencyMask::EMPTY.with_bit(900, true).with_bit(2, true);
        let reached =
            AdjacencyMask::from_words(&[4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1 << 4])
                .with_bit(2, false)
                .with_bit(2, true);
        assert_eq!(built, reached);
        assert_eq!(built.key(), reached.key());
        assert_eq!(built.cmp(&reached), std::cmp::Ordering::Equal);
        assert!(AdjacencyMask::from_word(7) < AdjacencyMask::from_word(8));

        let a = AdjacencyMask::EMPTY.with_bit(100, true);
        let b = AdjacencyMask::EMPTY.with_bit(101, true);
        assert_ne!(a.key(), b.key());
    }

    #[test]
    fn subset_and_overlap_follow_set_semantics() {
        let a = AdjacencyMask::EMPTY.with_bit(5, true).with_bit(100, true);
        let b = AdjacencyMask::EMPTY.with_bit(100, true);
        let c = AdjacencyMask::EMPTY.with_bit(101, true);
        assert!(a.contains_all(&b) && !b.contains_all(&a));
        assert!(a.intersects(&b) && !a.intersects(&c));
        assert!(a.contains_all(&AdjacencyMask::EMPTY));
        assert_eq!(a.union(&c).count_ones(), 3);
        assert_eq!(a.difference(&b), AdjacencyMask::EMPTY.with_bit(5, true));
    }

    #[test]
    fn wide_sets_that_differ_get_different_keys() {
        let a = AdjacencyMask::EMPTY.with_bit(100, true);
        let b = AdjacencyMask::EMPTY.with_bit(101, true);
        assert_ne!(a.key(), b.key());
        assert_eq!(a.key(), a.key());
    }

    #[test]
    fn a_chain_on_many_nodes_is_a_dag_and_closing_it_is_not() {
        let n = 40;
        let chain =
            (0..n - 1).fold(AdjacencyMask::EMPTY, |mask, i| set_edge(mask, n, i, i + 1, true));
        assert!(mask_is_dag(&chain, n));
        assert_eq!(chain.edges(n).count(), n - 1);
        assert!(has_edge(&chain, n, 38, 39) && !has_edge(&chain, n, 39, 38));
        let closed = set_edge(chain, n, n - 1, 0, true);
        assert!(!mask_is_dag(&closed, n));
        assert_eq!(parents_of(&closed, n, 0), vec![u32::try_from(n - 1).unwrap()]);
    }
}
