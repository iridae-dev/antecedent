//! Shared DAG scoring for Bayesian discovery (exact + MCMC).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod signed_uniform;
pub(crate) use signed_uniform::signed_uniform_local_table;

use std::sync::Arc;

use antecedent_core::VariableId;
use antecedent_data::TabularData;
use antecedent_state::{GraphScoreCacheKey, GraphScoreData, GraphScoreFamily, LocalScoreCache};

use crate::adjacency_mask::AdjacencyMask;
use crate::adjacency_mask::{fill_parents, parent_bits};
use crate::error::DiscoveryError;
use crate::graph_posterior::{EXACT_ENUM_MAX_NODES, GraphPrior, GraphPriorTable, edge_required};
use crate::pc::collect_float_columns;

/// Version stamped on every discovery [`GraphScoreCacheKey`].
///
/// These searches score the columns they were handed, not a data-catalog snapshot.
/// One literal keeps the copied `1`s from drifting apart and splitting the cache.
pub(crate) const GRAPH_SCORE_DATA_VERSION: u64 = 1;

/// Cache key for a local-score table over `n_vars` columns and `n_rows` rows.
///
/// Fingerprints use the same `u64` conversion every caller used (`n as u64` where `n`
/// fits, which every `usize` does).
pub(crate) fn graph_score_cache_key(
    family: GraphScoreFamily,
    n_vars: usize,
    n_rows: usize,
) -> GraphScoreCacheKey {
    GraphScoreCacheKey {
        data_version: GRAPH_SCORE_DATA_VERSION,
        family,
        var_fingerprint: u64::try_from(n_vars).unwrap_or(u64::MAX),
        penalty_fingerprint: u64::try_from(n_rows).unwrap_or(u64::MAX),
    }
}

/// Build column-major [`GraphScoreData`] from tabular float columns.
pub(crate) fn tabular_score_data(
    data: &TabularData,
    variables: &[VariableId],
) -> Result<GraphScoreData, DiscoveryError> {
    let col_owned = collect_float_columns(data, variables)?;
    let n_rows = col_owned[0].len();
    if n_rows < 2 {
        return Err(DiscoveryError::stats_msg("insufficient rows for graph score"));
    }
    for c in &col_owned {
        if c.len() != n_rows {
            return Err(DiscoveryError::data_msg("column length mismatch"));
        }
    }
    let n_vars = variables.len();
    let mut flat = Vec::with_capacity(n_vars.saturating_mul(n_rows));
    for c in &col_owned {
        flat.extend_from_slice(c.as_ref());
    }
    Ok(GraphScoreData::new(n_rows, n_vars, Arc::from(flat))?)
}

/// Score one DAG: BIC + log prior (`None` if invalid).
///
/// Uses [`LocalScoreCache::local_score`] only (does not mutate cached parent sets),
/// so MCMC proposals can reject without restoring graph state.
pub(crate) fn score_dag_mask(
    mask: &AdjacencyMask,
    n: usize,
    data: &GraphScoreData,
    cache: &mut LocalScoreCache,
    prior: &GraphPrior,
    variables: &[VariableId],
) -> Option<f64> {
    let mut parents = Vec::new();
    let table = GraphPriorTable::new(n, prior, variables);
    score_dag_mask_with_parents(mask, n, data, cache, &table, &mut parents)
}

/// [`score_dag_mask`] against a prior resolved once, reusing `parents` for every node's
/// parent list.
///
/// A sampler scores one mask per step; resolving the constraints per step would dominate the
/// run on a dozen variables. The stored local score is still keyed by a fresh `Arc` of those
/// indexes, in the same increasing order [`crate::graph_posterior::parents_of`] produces.
pub(crate) fn score_dag_mask_with_parents(
    mask: &AdjacencyMask,
    n: usize,
    data: &GraphScoreData,
    cache: &mut LocalScoreCache,
    prior: &GraphPriorTable,
    parents: &mut Vec<u32>,
) -> Option<f64> {
    let lp = prior.log_prior(mask)?;
    let mut total = lp;
    for node in 0..n {
        fill_parents(mask, n, node, parents);
        let pa = Arc::<[u32]>::from(parents.as_slice());
        let s = cache.local_score(data, crate::indexing::dense_u32(node), &pa).ok()?;
        if !s.is_finite() {
            return None;
        }
        total += s;
    }
    Some(total)
}

/// The log target of one sampler chain: BIC + log prior of a graph, and of a single node's
/// parent set.
///
/// A sampler asks for the whole graph once per proposal, and for single nodes when it resamples
/// parent sets exactly. The target is a trait so a test can run the same kernels on a target
/// with the data removed.
pub(crate) trait ChainTarget {
    /// Log target of `mask`; `None` when it is invalid (constraints, cycle, no finite score).
    fn score(&mut self, mask: &AdjacencyMask) -> Option<f64>;
    /// Log target of `node` having parent set `parents`; `None` when that is invalid. The sum
    /// over a valid graph's nodes is [`Self::score`].
    fn node_score(&mut self, node: usize, parents: &AdjacencyMask) -> Option<f64>;
    /// [`Self::node_score`] of the parent set at position `index` of one fixed list of sets for
    /// `node`. The list is the same on every call of one target, so a target may keep the value
    /// by position instead of resolving the set again.
    fn listed_node_score(
        &mut self,
        node: usize,
        index: usize,
        parents: &AdjacencyMask,
    ) -> Option<f64> {
        let _ = index;
        self.node_score(node, parents)
    }
    /// [`Self::score`] of `mask`, which the caller has established is a DAG, reusing the
    /// per-node terms in `from` for every node whose parent set `mask` leaves as it was, and
    /// leaving `mask`'s own terms in `into`. Equal to [`Self::score`] bit for bit.
    ///
    /// A target without per-node terms scores the whole mask and leaves `into` empty.
    fn score_dag_reusing(
        &mut self,
        mask: &AdjacencyMask,
        from: &NodeTerms,
        into: &mut NodeTerms,
    ) -> Option<f64> {
        let _ = from;
        into.clear();
        self.score(mask)
    }
}

/// The per-node local scores of one graph, with the graph they belong to.
///
/// A one-edge move changes the parent set of one node (two for a reversal), so a walker keeps
/// the terms of its current graph and the next proposal looks up only the nodes it changes.
/// The other terms are copied, and the total is summed afresh in node order from the log
/// prior, exactly as a full rescore adds them: no score difference is ever formed. The terms
/// carry their graph, so terms left behind by a move that bypassed them only cost reuse.
#[derive(Default)]
pub(crate) struct NodeTerms {
    mask: Option<AdjacencyMask>,
    terms: Vec<f64>,
}

impl NodeTerms {
    /// Invalidate the terms. The graph's allocation is kept for the next fill; terms are
    /// only read back once all `n` of them are present.
    fn clear(&mut self) {
        self.terms.clear();
    }

    /// The stored term of `node` when `mask` gives it the parents it had in the stored graph.
    fn reusable(&self, mask: &AdjacencyMask, n: usize, node: usize) -> Option<f64> {
        let base = self.mask.as_ref()?;
        if self.terms.len() != n {
            return None;
        }
        (0..n)
            .filter(|&p| p != node)
            .all(|p| base.has_edge(n, p, node) == mask.has_edge(n, p, node))
            .then(|| self.terms[node])
    }
}

/// [`ChainTarget`] scoring Gaussian BIC + prior, with its own local-score cache and parent-list
/// scratch.
pub(crate) struct ScoredTarget<'a> {
    n: usize,
    data: &'a GraphScoreData,
    cache: LocalScoreCache,
    prior: &'a GraphPriorTable,
    parents: Vec<u32>,
    /// [`ChainTarget::listed_node_score`] by node and position; `Unknown` is not yet computed.
    listed: Vec<Vec<ListedScore>>,
}

impl<'a> ScoredTarget<'a> {
    pub(crate) fn new(
        n: usize,
        data: &'a GraphScoreData,
        family: GraphScoreFamily,
        prior: &'a GraphPriorTable,
    ) -> Self {
        Self {
            n,
            data,
            cache: LocalScoreCache::new(graph_score_cache_key(family, n, data.n_rows)),
            prior,
            parents: Vec::with_capacity(n),
            listed: vec![Vec::new(); n],
        }
    }
}

impl ChainTarget for ScoredTarget<'_> {
    fn score(&mut self, mask: &AdjacencyMask) -> Option<f64> {
        score_dag_mask_with_parents(
            mask,
            self.n,
            self.data,
            &mut self.cache,
            self.prior,
            &mut self.parents,
        )
    }

    fn score_dag_reusing(
        &mut self,
        mask: &AdjacencyMask,
        from: &NodeTerms,
        into: &mut NodeTerms,
    ) -> Option<f64> {
        into.clear();
        let mut total = self.prior.log_prior_of_dag(mask)?;
        for node in 0..self.n {
            let s = if let Some(s) = from.reusable(mask, self.n, node) {
                s
            } else {
                fill_parents(mask, self.n, node, &mut self.parents);
                let pa = Arc::<[u32]>::from(self.parents.as_slice());
                let s =
                    self.cache.local_score(self.data, crate::indexing::dense_u32(node), &pa).ok();
                let Some(s) = s.filter(|s| s.is_finite()) else {
                    into.clear();
                    return None;
                };
                s
            };
            into.terms.push(s);
            total += s;
        }
        match &mut into.mask {
            Some(stored) => stored.clone_from(mask),
            None => into.mask = Some(mask.clone()),
        }
        Some(total)
    }

    fn node_score(&mut self, node: usize, parents: &AdjacencyMask) -> Option<f64> {
        let prior = self.prior.node_log_prior(node, parents)?;
        let set: Arc<[u32]> = parents.set_bits().filter(|&p| (p as usize) < self.n).collect();
        let local =
            self.cache.local_score(self.data, crate::indexing::dense_u32(node), &set).ok()?;
        local.is_finite().then_some(prior + local)
    }

    fn listed_node_score(
        &mut self,
        node: usize,
        index: usize,
        parents: &AdjacencyMask,
    ) -> Option<f64> {
        match self.listed.get(node).and_then(|row| row.get(index)).copied() {
            Some(ListedScore::Refused) => return None,
            Some(ListedScore::Scored(score)) => return Some(score),
            Some(ListedScore::Unknown) | None => {}
        }
        let value = self.node_score(node, parents);
        if let Some(row) = self.listed.get_mut(node) {
            if row.len() <= index {
                row.resize(index + 1, ListedScore::Unknown);
            }
            row[index] = value.map_or(ListedScore::Refused, ListedScore::Scored);
        }
        value
    }
}

/// One cell of the per-node score table: not yet asked, asked and refused, or asked and scored.
#[derive(Clone, Copy)]
enum ListedScore {
    Unknown,
    Refused,
    Scored(f64),
}

/// A [`ChainTarget`] several replicas of one chain share, so they share its score cache.
pub(crate) struct SharedTarget<T>(pub(crate) std::rc::Rc<std::cell::RefCell<T>>);

impl<T> Clone for SharedTarget<T> {
    fn clone(&self) -> Self {
        Self(std::rc::Rc::clone(&self.0))
    }
}

impl<T: ChainTarget> ChainTarget for SharedTarget<T> {
    fn score(&mut self, mask: &AdjacencyMask) -> Option<f64> {
        self.0.borrow_mut().score(mask)
    }

    fn node_score(&mut self, node: usize, parents: &AdjacencyMask) -> Option<f64> {
        self.0.borrow_mut().node_score(node, parents)
    }

    fn listed_node_score(
        &mut self,
        node: usize,
        index: usize,
        parents: &AdjacencyMask,
    ) -> Option<f64> {
        self.0.borrow_mut().listed_node_score(node, index, parents)
    }

    fn score_dag_reusing(
        &mut self,
        mask: &AdjacencyMask,
        from: &NodeTerms,
        into: &mut NodeTerms,
    ) -> Option<f64> {
        self.0.borrow_mut().score_dag_reusing(mask, from, into)
    }
}

/// Scores every DAG of an exhaustive enumeration from a table of local scores.
///
/// Over `n` labelled nodes there are only `n * 2^(n-1)` distinct `(node, parent set)` local
/// scores, so each is computed once up front and a mask is then scored by summation, in node
/// order, exactly as [`score_dag_mask`] does. The table has `n * 2^n` entries, so it is built
/// only for the node counts exhaustive enumeration reaches ([`EXACT_ENUM_MAX_NODES`]); a parent
/// set is indexed by the subset of the `n` nodes it names.
pub(crate) struct DagScorer {
    n: usize,
    prior: GraphPriorTable,
    /// `local[node << n | subset]` (`subset` has bit `p` for parent `p`): `None` when the score is not finite or not computable.
    local: Vec<Option<f64>>,
}

impl DagScorer {
    pub(crate) fn new(
        n: usize,
        data: &GraphScoreData,
        family: GraphScoreFamily,
        prior: &GraphPrior,
        variables: &[VariableId],
    ) -> Self {
        assert!(
            n <= EXACT_ENUM_MAX_NODES,
            "DagScorer tabulates n * 2^n local scores and serves exhaustive enumeration only"
        );
        let mut cache = LocalScoreCache::new(graph_score_cache_key(family, n, data.n_rows));
        let mut local = vec![None; n << n];
        for node in 0..n {
            for parents in 0..(1usize << n) {
                if parents & (1 << node) != 0 {
                    continue;
                }
                let pa: Arc<[u32]> = (0..n)
                    .filter(|&p| parents & (1 << p) != 0)
                    .map(|p| u32::try_from(p).unwrap_or(u32::MAX))
                    .collect();
                local[(node << n) | parents] = u32::try_from(node)
                    .ok()
                    .and_then(|node| cache.local_score(data, node, &pa).ok())
                    .filter(|s| s.is_finite());
            }
        }
        Self { n, prior: GraphPriorTable::new(n, prior, variables), local }
    }

    /// BIC + log prior of `mask` (`None` if invalid), bit-identical to [`score_dag_mask`].
    pub(crate) fn score(&self, mask: &AdjacencyMask) -> Option<f64> {
        let n = self.n;
        let mut total = self.prior.log_prior(mask)?;
        for node in 0..n {
            let parents =
                parent_bits(mask, n, node).set_bits().fold(0usize, |subset, p| subset | (1 << p));
            total += self.local[(node << n) | parents]?;
        }
        Some(total)
    }
}

/// Start mask samplers inside the constrained support rather than hoping that
/// one-edge proposals can cross a region of zero prior probability.
pub(crate) fn initial_scored_mask(
    n: usize,
    data: &GraphScoreData,
    family: GraphScoreFamily,
    prior: &GraphPrior,
    variables: &[VariableId],
) -> Result<(AdjacencyMask, f64), DiscoveryError> {
    let mut mask = AdjacencyMask::EMPTY;
    for i in 0..n {
        for j in 0..n {
            if i != j && edge_required(&prior.constraints, variables, i, j) {
                mask.set_edge(n, i, j, true);
            }
        }
    }
    let mut cache = LocalScoreCache::new(graph_score_cache_key(family, n, data.n_rows));
    let score = score_dag_mask(&mask, n, data, &mut cache, prior, variables)
        .filter(|s| s.is_finite())
        .ok_or_else(|| {
            DiscoveryError::unsupported(
                "required-edge graph is cyclic, violates constraints, or has no finite score",
            )
        })?;
    Ok((mask, score))
}

#[cfg(test)]
mod tests {
    use antecedent_core::CausalRng;

    use super::*;
    use crate::adjacency_mask::mask_is_dag;

    /// A parent set looked up by its position in a list gives `node_score` bit for bit, on the
    /// first ask and from the table afterwards, whether the score is finite or refused.
    #[test]
    fn listed_node_scores_match_node_score_bit_for_bit() {
        let n = 4;
        let mut source = CausalRng::from_seed(9);
        let cols: Vec<Vec<f64>> =
            (0..n).map(|_| (0..60).map(|_| source.next_f64() * 2.0 - 1.0).collect()).collect();
        let names: Vec<String> = (0..n).map(|i| format!("v{i}")).collect();
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let table = crate::test_tables::continuous_table(&refs, cols);
        let vars: Vec<VariableId> =
            (0..n).map(|i| VariableId::from_raw(u32::try_from(i).unwrap())).collect();
        let data = tabular_score_data(&table, &vars).unwrap();
        let mut prior = GraphPrior::uniform();
        prior.edge_inclusion = Some(0.3);
        prior.constraints.forbidden = Arc::from([crate::graph_posterior::static_link(&vars, 2, 1)]);
        let prior_table = GraphPriorTable::new(n, &prior, &vars);
        let mut direct = ScoredTarget::new(n, &data, GraphScoreFamily::GaussianBic, &prior_table);
        let mut listed = ScoredTarget::new(n, &data, GraphScoreFamily::GaussianBic, &prior_table);
        let sets: Vec<AdjacencyMask> = (0..1u32 << n)
            .map(|bits| {
                let mut set = AdjacencyMask::EMPTY;
                for p in (0..n).filter(|p| bits & (1 << p) != 0) {
                    set.set_bit(u32::try_from(p).unwrap(), true);
                }
                set
            })
            .collect();
        for _ in 0..2 {
            for node in 0..n {
                for (index, set) in sets.iter().enumerate() {
                    // A node is never its own parent; the prior counts candidates without it.
                    if set.bit(u32::try_from(node).unwrap()) {
                        continue;
                    }
                    assert_eq!(
                        direct.node_score(node, set).map(f64::to_bits),
                        listed.listed_node_score(node, index, set).map(f64::to_bits),
                    );
                }
            }
        }
    }

    /// Along a walk of one-edge moves (adds, deletions, reversals, kept or discarded), scoring a
    /// DAG from the previous graph's per-node terms gives the full rescore bit for bit, under a
    /// flat prior and under an edge-inclusion prior with a forbidden edge.
    #[test]
    fn reusing_node_terms_matches_the_full_rescore_bit_for_bit() {
        let n = 6;
        let mut source = CausalRng::from_seed(5);
        let mut cols: Vec<Vec<f64>> = Vec::new();
        for k in 0..n {
            let col: Vec<f64> = (0..80)
                .map(|r| {
                    let noise = source.next_f64() * 2.0 - 1.0;
                    if k == 0 { noise } else { 0.7 * cols[k - 1][r] + noise }
                })
                .collect();
            cols.push(col);
        }
        let names: Vec<String> = (0..n).map(|i| format!("v{i}")).collect();
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let table = crate::test_tables::continuous_table(&refs, cols);
        let vars: Vec<VariableId> =
            (0..n).map(|i| VariableId::from_raw(u32::try_from(i).unwrap())).collect();
        let data = tabular_score_data(&table, &vars).unwrap();
        let mut forbidding = GraphPrior::uniform();
        forbidding.edge_inclusion = Some(0.3);
        forbidding.constraints.forbidden =
            Arc::from([crate::graph_posterior::static_link(&vars, 2, 4)]);
        for prior in [GraphPrior::uniform(), forbidding] {
            let prior_table = GraphPriorTable::new(n, &prior, &vars);
            let mut full = ScoredTarget::new(n, &data, GraphScoreFamily::GaussianBic, &prior_table);
            let mut reusing =
                ScoredTarget::new(n, &data, GraphScoreFamily::GaussianBic, &prior_table);
            let (mut terms, mut pending) = (NodeTerms::default(), NodeTerms::default());
            let mut mask = AdjacencyMask::EMPTY;
            let mut rng = CausalRng::from_seed(11);
            let mut compared = 0usize;
            for _ in 0..2_000 {
                let i = crate::indexing::bounded_index(rng.next_u64(), n);
                let j = crate::indexing::bounded_index(rng.next_u64(), n);
                if i == j {
                    continue;
                }
                let mut next = mask.clone();
                if next.has_edge(n, i, j) {
                    next.set_edge(n, i, j, false);
                    if rng.next_f64() < 0.5 {
                        next.set_edge(n, j, i, true);
                    }
                } else if !next.has_edge(n, j, i) {
                    next.set_edge(n, i, j, true);
                }
                if !mask_is_dag(&next, n) {
                    continue;
                }
                let want = full.score(&next);
                let got = reusing.score_dag_reusing(&next, &terms, &mut pending);
                assert_eq!(want.map(f64::to_bits), got.map(f64::to_bits));
                compared += 1;
                if got.is_some() && rng.next_f64() < 0.7 {
                    mask = next;
                    std::mem::swap(&mut terms, &mut pending);
                }
            }
            assert!(compared > 500, "{compared}");
        }
    }
}
