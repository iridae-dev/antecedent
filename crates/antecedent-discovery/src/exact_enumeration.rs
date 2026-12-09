//! Exact DAG posterior enumeration for small graphs.
//!
//! The default engine lists every labeled DAG on at most [`EXACT_ENUM_MAX_NODES`] nodes and
//! samples a wider graph with order MCMC. A caller who declares a wider listing gets that
//! listing when the execution pool holds its byte quote, and a search receipt when it does
//! not. Exact edge marginals come from the subset recursion of [`crate::exact_dag_marginals`],
//! which does not list graphs.
//!
//! "Exact" means every DAG is enumerated, not that the weights are exact posterior
//! probabilities: each graph's weight is `exp(BIC + log prior)`, the BIC approximation to the
//! marginal likelihood. Graphs with no finite score — constraint-violating ones, and ones
//! containing a deterministic relation (zero residual variance), which BIC cannot score — are
//! excluded from the support; their count is `rejected_invalid` and is stated in the
//! diagnostics notes.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::execution::MapExecutionError;
use antecedent_core::search::{SearchBudget, SearchLimits};
use antecedent_core::{ExecutionContext, VariableId};
use antecedent_data::TabularData;
use antecedent_prob::kish_ess;
use antecedent_state::GraphScoreFamily;

use crate::adjacency_mask::AdjacencyMask;
use crate::engine::DiscoveryWorkspace;
use crate::error::DiscoveryError;
use crate::graph_posterior::{
    EXACT_ENUM_MAX_NODES, GraphPosterior, GraphPosteriorEngine, GraphPrior, SamplingSummary,
    accumulate_marginals, analytic_graph_diagnostics, edge_bit, normalize_log_weights,
};
use crate::graph_score::{DagScorer, tabular_score_data};

/// Exact enumeration engine for labeled DAGs.
///
/// The default width is [`EXACT_ENUM_MAX_NODES`]. Above that width the run is routed to
/// [`crate::OrderMcmc`] when [`Self::route_larger`] is set (the default), and the posterior
/// says so in its diagnostics notes and algorithm tag. A declared wider listing is enumerated
/// when the pool holds the byte quote; a quote the pool does not hold is a receipt, and the
/// sampler is not entered.
#[derive(Clone, Debug)]
pub struct ExactDagPosterior {
    /// Declared enumeration width (defaults to [`EXACT_ENUM_MAX_NODES`]).
    pub max_nodes: usize,
    /// Sample larger problems with order MCMC instead of refusing them.
    pub route_larger: bool,
}

impl Default for ExactDagPosterior {
    fn default() -> Self {
        Self::new()
    }
}

impl ExactDagPosterior {
    /// Default exact engine.
    #[must_use]
    pub fn new() -> Self {
        Self { max_nodes: EXACT_ENUM_MAX_NODES, route_larger: true }
    }

    /// Refuse, rather than sample, a problem above the enumeration cap.
    #[must_use]
    pub fn with_route_larger(mut self, route_larger: bool) -> Self {
        self.route_larger = route_larger;
        self
    }

    /// Declare the enumeration width. The pool admits the byte quote of a listing this wide;
    /// the declaration is not clamped to [`EXACT_ENUM_MAX_NODES`].
    #[must_use]
    pub fn with_max_nodes(mut self, max_nodes: usize) -> Self {
        self.max_nodes = max_nodes;
        self
    }

    /// Run exact posterior inference.
    ///
    /// # Errors
    ///
    /// Unsupported size, data/score failures, empty valid support, or memory budget.
    #[allow(
        clippy::too_many_lines,
        reason = "one algorithm pipeline over shared mutable graph state; the phases are marked in place"
    )]
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled DiscoverStatic route, which runs this kernel function with the same inputs"
    )]
    pub fn run(
        &self,
        data: &TabularData,
        variables: &[VariableId],
        prior: &GraphPrior,
        score_family: GraphScoreFamily,
        workspace: &mut DiscoveryWorkspace,
        ctx: &ExecutionContext,
    ) -> Result<GraphPosterior, DiscoveryError> {
        self.run_kernel(data, variables, prior, score_family, workspace, ctx)
    }

    #[doc(hidden)]
    #[allow(
        clippy::too_many_lines,
        reason = "one algorithm pipeline over shared mutable graph state; the phases are marked in place"
    )]
    pub fn run_kernel(
        &self,
        data: &TabularData,
        variables: &[VariableId],
        prior: &GraphPrior,
        score_family: GraphScoreFamily,
        workspace: &mut DiscoveryWorkspace,
        ctx: &ExecutionContext,
    ) -> Result<GraphPosterior, DiscoveryError> {
        prior.validate_for(variables)?;
        prior.constraints.validate()?;
        let n = variables.len();
        if n == 0 {
            return Err(DiscoveryError::unsupported(
                "exact DAG posterior requires at least one variable",
            ));
        }
        if n > self.max_nodes {
            if self.route_larger {
                return Self::sample_instead(
                    data,
                    variables,
                    prior,
                    score_family,
                    workspace,
                    ctx,
                    self.max_nodes,
                );
            }
            let bytes = enumeration_bytes(n).max(1);
            return match admit_quote(
                ctx,
                self.max_nodes,
                bytes,
                u64::try_from(n).unwrap_or(u64::MAX),
                "exact DAG enumeration",
            ) {
                Err(error) => Err(error),
                Ok(()) => Err(DiscoveryError::unsupported("exact DAG enumeration was not entered")),
            };
        }

        let bytes = enumeration_bytes(n);
        let route = "exact DAG enumeration";
        let budget = check_quote(ctx, usize::MAX, bytes, 0, route)?;

        let score_data = tabular_score_data(data, variables)?;
        if !matches!(
            score_family,
            GraphScoreFamily::GaussianBic | GraphScoreFamily::GaussianSignedUniform
        ) {
            return Err(DiscoveryError::unsupported(
                "exact DAG posterior supports GaussianBic or GaussianSignedUniform",
            ));
        }
        // The listing's node set is a byte. Eight is that width; a wider listing is not entered.
        if n > MAX_ENUM_NODES {
            return match admit_quote(
                ctx,
                MAX_ENUM_NODES,
                bytes,
                u64::try_from(n).unwrap_or(u64::MAX),
                "exact DAG enumeration",
            ) {
                Err(error) => Err(error),
                Ok(()) => Err(DiscoveryError::unsupported("exact DAG enumeration was not entered")),
            };
        }

        let _listing = budget.lease_storage(bytes).map_err(|stop| {
            quote_error(&budget.receipt(stop, Vec::new(), vec![route.to_owned()]))
        })?;
        let mut masks = enumerate_unique_dags(n);
        let scored = if n <= EXACT_ENUM_MAX_NODES
            || score_family == GraphScoreFamily::GaussianSignedUniform
        {
            let scorer = if score_family == GraphScoreFamily::GaussianSignedUniform {
                DagScorer::signed_uniform(&score_data, prior, variables, ctx)?
            } else {
                DagScorer::new(n, &score_data, score_family, prior, variables)
            };
            ctx.map_indexed(masks.len(), |index, inner| {
                if inner.cancellation.is_cancelled() {
                    return Err(DiscoveryError::Cancelled);
                }
                Ok(match scorer.score(&masks[index]) {
                    Some(lw) => (lw, 0u64),
                    None => (f64::NEG_INFINITY, 1u64),
                })
            })?
        } else {
            ctx.map_indexed(masks.len(), |index, inner| {
                if inner.cancellation.is_cancelled() {
                    return Err(DiscoveryError::Cancelled);
                }
                let mut cache = antecedent_state::LocalScoreCache::new(
                    crate::graph_score::graph_score_cache_key(score_family, n, score_data.n_rows),
                );
                Ok(
                    match crate::graph_score::score_dag_mask(
                        &masks[index],
                        n,
                        &score_data,
                        &mut cache,
                        prior,
                        variables,
                    ) {
                        Some(lw) => (lw, 0u64),
                        None => (f64::NEG_INFINITY, 1u64),
                    },
                )
            })?
        };
        if ctx.cancellation.is_cancelled() {
            return Err(DiscoveryError::Cancelled);
        }

        // Compact the mask listing in place and retain only finite log weights.
        let kept = scored.iter().filter(|(log_weight, _)| log_weight.is_finite()).count();
        if kept == 0 {
            return Err(DiscoveryError::unsupported("no constraint-valid DAGs under prior"));
        }
        let mut kept_log = Vec::with_capacity(kept);
        let mut scored = scored.into_iter();
        let mut rejected = 0u64;
        masks.retain(|_| {
            let (log_weight, invalid) = scored.next().expect("one score per mask");
            rejected += invalid;
            if log_weight.is_finite() {
                kept_log.push(log_weight);
                true
            } else {
                false
            }
        });
        drop(scored);

        let weights = normalize_log_weights(&kept_log)?;
        drop(kept_log);
        let ess = kish_ess(&weights);
        let (edge, orient) = accumulate_marginals(n, &weights, &masks);
        let mut diagnostics = analytic_graph_diagnostics(masks.len(), ess);
        if rejected > 0 && score_family == GraphScoreFamily::GaussianSignedUniform {
            diagnostics
                .notes
                .push(format!("{rejected} graph(s) excluded by the declared prior").into());
        } else if rejected > 0 {
            diagnostics.notes.push(std::sync::Arc::from(format!(
                "{rejected} graph(s) excluded: constraint-violating or no finite BIC score \
                 (e.g. a deterministic relation)"
            )));
        }
        GraphPosterior::from_atoms(
            n,
            weights,
            masks,
            edge,
            orient,
            SamplingSummary { ess, diagnostics, rejected_invalid: rejected },
        )
        .map(|posterior| {
            posterior.with_algorithm(if score_family == GraphScoreFamily::GaussianSignedUniform {
                "exact_dag_posterior.gaussian_signed_uniform"
            } else {
                "exact_dag_posterior"
            })
        })
    }
}

impl ExactDagPosterior {
    /// A problem above the enumeration cap, sampled by order MCMC and labelled as such.
    fn sample_instead(
        data: &TabularData,
        variables: &[VariableId],
        prior: &GraphPrior,
        score_family: GraphScoreFamily,
        workspace: &mut DiscoveryWorkspace,
        ctx: &ExecutionContext,
        cap: usize,
    ) -> Result<GraphPosterior, DiscoveryError> {
        let mut posterior = crate::OrderMcmc::new()
            .run_kernel(data, variables, prior, score_family, workspace, ctx)?
            .with_algorithm("order_mcmc");
        posterior.push_note(format!(
            "{} variables exceed the enumeration limit of {cap}: the posterior was sampled by \
             order MCMC, not enumerated; its marginals carry Monte-Carlo error",
            variables.len()
        ));
        Ok(posterior)
    }
}

impl GraphPosteriorEngine for ExactDagPosterior {
    fn infer_graphs(
        &self,
        data: &TabularData,
        variables: &[VariableId],
        prior: &GraphPrior,
        score_family: GraphScoreFamily,
        ctx: &ExecutionContext,
    ) -> Result<GraphPosterior, DiscoveryError> {
        let mut ws = DiscoveryWorkspace::default();
        self.run_kernel(data, variables, prior, score_family, &mut ws, ctx)
    }
}

fn exact_dag_count(n: usize) -> u64 {
    const KNOWN: [u64; 7] = [1, 1, 3, 25, 543, 29_281, 3_781_503];
    KNOWN
        .get(n)
        .copied()
        .unwrap_or_else(|| antecedent_core::graph_imputation_contract::labeled_dag_count(n))
}

/// Peak array storage while building, scoring, compacting, and publishing the listing.
pub(crate) fn enumeration_bytes(n: usize) -> u64 {
    let count = exact_dag_count(n);
    let word = size_of::<u64>() as u64;
    let mask = size_of::<AdjacencyMask>() as u64;
    let weight = size_of::<f64>() as u64;
    let score = size_of::<(f64, u64)>() as u64;
    let slot = size_of::<Option<Result<(f64, u64), MapExecutionError<DiscoveryError>>>>() as u64;
    let listing = count.saturating_mul(mask + word);
    // The indexed map's slots live while its result vector is collected. Allow for both
    // old and new output buffers when the vector grows geometrically.
    let scoring = count.saturating_mul(mask + slot + 3 * score).saturating_add(4 * score);
    let filtering = count.saturating_mul(mask + 2 * score + weight).saturating_add(4 * score);
    let normalizing = count.saturating_mul(mask + 2 * weight);
    // Publishing copies the masks into an Arc while the source vec is still live.
    // Weights, graph keys and two marginal arrays are also charged for construction.
    let publishing = count
        .saturating_mul(2 * mask + 2 * weight + 2 * word)
        .saturating_add((n as u64).saturating_pow(2).saturating_mul(3 * weight));
    listing.max(scoring).max(filtering).max(normalizing).max(publishing)
}

/// Admit `memory` bytes and `work` operations against the execution, before the search is entered.
///
/// The effective memory cap is the smaller of `memory` and the pool. A miss is a resource
/// receipt. Cancellation is [`DiscoveryError::Cancelled`].
pub(crate) fn admit_quote(
    ctx: &ExecutionContext,
    operations: usize,
    memory: u64,
    work: u64,
    unevaluated: &str,
) -> Result<(), DiscoveryError> {
    check_quote(ctx, operations, memory, work, unevaluated).map(|_| ())
}

fn check_quote<'a>(
    ctx: &'a ExecutionContext,
    operations: usize,
    memory: u64,
    work: u64,
    unevaluated: &str,
) -> Result<SearchBudget<'a>, DiscoveryError> {
    let budget =
        SearchBudget::with_memory(SearchLimits { operations, depth: 1 }, memory.max(1), ctx)
            .map_err(|receipt| quote_error(&receipt))?;
    if let Err(stop) = budget.admits(1, memory.max(1), work) {
        return Err(quote_error(&budget.receipt(stop, Vec::new(), vec![unevaluated.to_owned()])));
    }
    Ok(budget)
}

fn quote_error(receipt: &antecedent_core::search::SearchReceipt) -> DiscoveryError {
    use antecedent_core::search::SearchStop;
    if receipt.stop == SearchStop::Cancelled {
        DiscoveryError::Cancelled
    } else {
        DiscoveryError::Resource(receipt.summary())
    }
}

/// Every labeled DAG on `n` nodes exactly once, as packed adjacency masks in ascending order.
///
/// At most [`MAX_ENUM_NODES`] nodes, so every mask lives in word 0 of its [`AdjacencyMask`].
///
/// Built by adding node `k` to each DAG on nodes `0..k`: choose its children `T`, then its
/// parents from the nodes that are not `T` or a descendant of `T` (those would close a cycle).
/// Removing the highest node maps each DAG back to a unique smaller one, so no deduplication
/// is needed.
pub(crate) fn enumerate_unique_dags(n: usize) -> Vec<AdjacencyMask> {
    assert!(n <= MAX_ENUM_NODES, "DAG enumeration packs masks into one word");
    let mut bit = [[0u64; MAX_ENUM_NODES]; MAX_ENUM_NODES];
    for (from, row) in bit.iter_mut().enumerate().take(n) {
        for (to, slot) in row.iter_mut().enumerate().take(n) {
            if from != to {
                *slot = 1u64 << edge_bit(n, from, to);
            }
        }
    }
    let count = usize::try_from(exact_dag_count(n)).expect("exact DAG listing fits usize");
    let mut words = Vec::with_capacity(count);
    grow_dags(n, 0, [0u8; MAX_ENUM_NODES], 0, &bit, &mut words);
    words.sort_unstable();
    let mut masks = Vec::with_capacity(count);
    masks.extend(words.into_iter().map(AdjacencyMask::from_word));
    masks
}

/// Representation width of the DAG listing, not a resource limit: descendant sets are `u8`
/// bitmasks and the edge bits of eight nodes (56) fill one `u64` word. The listing grows as
/// the labeled-DAG count (over 7.8e11 at eight nodes), so the byte quote charged against the
/// context refuses first; a wider declaration is refused with that quote's receipt.
const MAX_ENUM_NODES: usize = 8;

/// `descendants[v]` holds the strict descendants of `v` among the first `k` nodes.
fn grow_dags(
    n: usize,
    k: usize,
    descendants: [u8; MAX_ENUM_NODES],
    mask: u64,
    bit: &[[u64; MAX_ENUM_NODES]; MAX_ENUM_NODES],
    out: &mut Vec<u64>,
) {
    if k == n {
        out.push(mask);
        return;
    }
    // `k < n <= 8`, so a node set over the first `k` nodes fits a byte.
    let all = (1u8 << k) - 1;
    for children in 0..=all {
        let mut reach = children;
        let mut with_children = mask;
        for (v, &below) in descendants.iter().enumerate().take(k) {
            if children & (1 << v) != 0 {
                reach |= below;
                with_children |= bit[k][v];
            }
        }
        let free = !reach & all;
        let mut parents = free;
        loop {
            let mut next = descendants;
            let mut next_mask = with_children;
            for u in 0..k {
                if parents & (1 << u) != 0 {
                    next_mask |= bit[u][k];
                }
                if parents & (1 << u) != 0 || descendants[u] & parents != 0 {
                    next[u] |= reach | (1 << k);
                }
            }
            next[k] = reach;
            grow_dags(n, k + 1, next, next_mask, bit, out);
            if parents == 0 {
                break;
            }
            parents = (parents - 1) & free;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use antecedent_core::{
        CausalSchemaBuilder, ExecutionContext, MeasurementSpec, RoleHint, SmallRoleSet, ValueType,
    };
    use antecedent_data::{
        Float64Column, OwnedColumn, OwnedColumnarStorage, TabularData, ValidityBitmap,
    };
    use antecedent_state::GraphScoreFamily;

    use crate::adjacency_mask::{has_edge, set_edge};
    use crate::graph_posterior::{GraphPrior, edge_bit};

    fn chain_tabular(n_rows: usize, seed: u64) -> (TabularData, Vec<VariableId>) {
        let mut rng = antecedent_core::CausalRng::from_seed(seed);
        let mut a = vec![0.0; n_rows];
        let mut bb = vec![0.0; n_rows];
        let mut c = vec![0.0; n_rows];
        for i in 0..n_rows {
            a[i] = rng.next_f64() * 2.0 - 1.0;
            bb[i] = 1.5 * a[i] + 0.15 * (rng.next_f64() * 2.0 - 1.0);
            c[i] = 1.2 * bb[i] + 0.15 * (rng.next_f64() * 2.0 - 1.0);
        }
        let data = crate::test_tables::continuous_table(&["a", "b", "c"], vec![a, bb, c]);
        let vars: Vec<_> = (0..3).map(VariableId::from_raw).collect();
        (data, vars)
    }

    #[test]
    fn enumerates_known_dag_counts() {
        assert_eq!(enumerate_unique_dags(1).len(), 1);
        assert_eq!(enumerate_unique_dags(2).len(), 3);
        assert_eq!(enumerate_unique_dags(3).len(), 25);
        assert_eq!(enumerate_unique_dags(4).len(), 543);
    }

    #[test]
    fn enumeration_is_the_sorted_set_of_acyclic_masks() {
        assert_eq!(enumerate_unique_dags(0), vec![AdjacencyMask::EMPTY]);
        for n in 1..=4usize {
            let bits = n * (n - 1);
            let expected: Vec<AdjacencyMask> = (0..(1u64 << bits))
                .filter(|&m| crate::adjacency_mask::mask_is_dag(m, n))
                .map(AdjacencyMask::from_word)
                .collect();
            assert_eq!(enumerate_unique_dags(n), expected, "n={n}");
        }
        assert_eq!(enumerate_unique_dags(5).len(), 29_281);
    }

    #[test]
    fn dag_scorer_matches_per_mask_scoring() {
        let (data, vars) = chain_tabular(60, 3);
        let n = 3;
        let score_data = tabular_score_data(&data, &vars).unwrap();
        let prior = GraphPrior::bernoulli_edges(0.3).unwrap().with_constraints(
            crate::DiscoveryConstraints { max_parents: Some(1), ..Default::default() },
        );
        let scorer = DagScorer::new(n, &score_data, GraphScoreFamily::GaussianBic, &prior, &vars);
        let mut cache =
            antecedent_state::LocalScoreCache::new(crate::graph_score::graph_score_cache_key(
                GraphScoreFamily::GaussianBic,
                n,
                score_data.n_rows,
            ));
        for word in 0..(1u64 << (n * (n - 1))) {
            let mask = AdjacencyMask::from_word(word);
            let direct = crate::graph_score::score_dag_mask(
                &mask,
                n,
                &score_data,
                &mut cache,
                &prior,
                &vars,
            );
            assert_eq!(scorer.score(&mask).map(f64::to_bits), direct.map(f64::to_bits));
        }
    }

    #[test]
    fn chain_recovers_adjacent_edges() {
        let (data, vars) = chain_tabular(200, 7);
        let eng = ExactDagPosterior::new();
        let prior = GraphPrior::uniform();
        let ctx = ExecutionContext::for_tests(1);
        let mut ws = DiscoveryWorkspace::default();
        let post = eng
            .run_kernel(&data, &vars, &prior, GraphScoreFamily::GaussianBic, &mut ws, &ctx)
            .unwrap();
        assert!(post.diagnostics().converged);
        assert_eq!(post.algorithm().map(|a| &**a), Some("exact_dag_posterior"));
        let n = 3;
        // Chain A→B→C is Markov-equivalent to A←B←C and A←B→C; assert skeleton
        // mass, not a single orientation.
        let sk01 = post.edge_marginals()[1] + post.edge_marginals()[n];
        let sk12 = post.edge_marginals()[n + 2] + post.edge_marginals()[2 * n + 1];
        let sk02 = post.edge_marginals()[2] + post.edge_marginals()[2 * n];
        assert!(sk01 > 0.5, "P(A—B)={sk01}");
        assert!(sk12 > 0.5, "P(B—C)={sk12}");
        assert!(sk02 < 0.3, "P(A—C)={sk02}");
        let samples = post.to_weighted_samples().unwrap();
        assert!((samples.total_weight() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn rejects_oversized() {
        let mut b = CausalSchemaBuilder::new();
        for i in 0..7 {
            b.add_variable(
                format!("v{i}"),
                ValueType::Continuous,
                SmallRoleSet::from_hint(RoleHint::Context),
                None,
                None,
                MeasurementSpec::default(),
            )
            .unwrap();
        }
        let schema = b.build().unwrap();
        let vars: Vec<_> = (0..7).map(VariableId::from_raw).collect();
        let cols: Vec<_> = vars
            .iter()
            .map(|&id| {
                OwnedColumn::Float64(
                    Float64Column::new(
                        id,
                        Arc::from([0.0_f64, 1.0, 2.0]),
                        ValidityBitmap::all_valid(3),
                    )
                    .unwrap(),
                )
            })
            .collect();
        let storage = OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap();
        let data = TabularData::new(storage);
        let err = ExactDagPosterior::new()
            .with_route_larger(false)
            .infer_graphs(
                &data,
                &vars,
                &GraphPrior::uniform(),
                GraphScoreFamily::GaussianBic,
                &ExecutionContext::for_tests(0),
            )
            .unwrap_err();
        let text = err.to_string();
        assert!(text.contains("search.operations"), "{text}");
        assert!(text.contains("exact DAG enumeration"), "{text}");
        assert!(!text.contains("order MCMC"), "{text}");
    }

    #[test]
    fn cycle_mask_excluded_from_enumeration() {
        let n = 3;
        let mut cyc = AdjacencyMask::EMPTY;
        cyc = set_edge(cyc, n, 0, 1, true);
        cyc = set_edge(cyc, n, 1, 2, true);
        cyc = set_edge(cyc, n, 2, 0, true);
        assert!(!enumerate_unique_dags(n).contains(&cyc));
        assert!(!has_edge(AdjacencyMask::EMPTY, n, 0, 1));
        let _ = edge_bit(n, 0, 1);
    }
    #[test]
    fn exact_enumeration_honors_memory_budget_and_hard_node_cap() {
        let (data, variables) = chain_tabular(20, 5);
        let mut context = ExecutionContext::for_tests(1);
        context.set_memory_limit(Some(1));
        let result = ExactDagPosterior::new().run_kernel(
            &data,
            &variables,
            &GraphPrior::uniform(),
            GraphScoreFamily::GaussianBic,
            &mut DiscoveryWorkspace::default(),
            &context,
        );
        let text = result.unwrap_err().to_string();
        assert!(text.contains("search.memory"), "{text}");
        assert!(text.contains("exact DAG enumeration"), "{text}");
        // A declared width of 100 still does not enter the listing when the pool is short of the quote.
        let engine = ExactDagPosterior { max_nodes: 100, route_larger: false };
        let variables: Vec<_> = (0..7).map(VariableId::from_raw).collect();
        let error = engine
            .run_kernel(
                &data,
                &variables,
                &GraphPrior::uniform(),
                GraphScoreFamily::GaussianBic,
                &mut DiscoveryWorkspace::default(),
                &context,
            )
            .unwrap_err();
        let text = error.to_string();
        assert!(text.contains("search.memory"), "{text}");
        assert!(!text.contains("order MCMC"), "{text}");
    }

    #[test]
    fn seven_nodes_are_quoted_against_the_pool() {
        let bytes = enumeration_bytes(7);
        let count = 1_138_779_265;
        assert_eq!(exact_dag_count(7), count);
        let masks_only = count * size_of::<AdjacencyMask>() as u64;
        assert!(bytes >= masks_only + count * size_of::<(f64, u64)>() as u64);
        let mut ctx = ExecutionContext::for_tests(1);
        ctx.set_memory_limit(Some(bytes));
        admit_quote(&ctx, usize::MAX, bytes, 0, "exact DAG enumeration").unwrap();
        ctx.set_memory_limit(Some(bytes - 1));
        let text = admit_quote(&ctx, usize::MAX, bytes, 0, "exact DAG enumeration")
            .unwrap_err()
            .to_string();
        assert!(text.contains("search.memory"), "{text}");
        assert!(text.contains("unevaluated [exact DAG enumeration]"), "{text}");
        assert!(!text.contains("at most"), "{text}");
        let engine = ExactDagPosterior::new();
        ctx.set_memory_limit(Some(masks_only));
        let (data, _) = chain_tabular(20, 5);
        let variables: Vec<_> = (0..7).map(VariableId::from_raw).collect();
        let text = engine
            .clone()
            .with_max_nodes(7)
            .run_kernel(
                &data,
                &variables,
                &GraphPrior::uniform(),
                GraphScoreFamily::GaussianBic,
                &mut DiscoveryWorkspace::default(),
                &ctx,
            )
            .unwrap_err()
            .to_string();
        assert!(text.contains("search.memory"), "{text}");
        assert!(text.contains("unevaluated [exact DAG enumeration]"), "{text}");
        assert_eq!(engine.max_nodes, EXACT_ENUM_MAX_NODES);
        assert!(engine.route_larger);
        assert_eq!(engine.with_max_nodes(7).max_nodes, 7);
    }

    /// `cargo test --profile bench -p antecedent-discovery --lib exact_enumeration::tests::timing -- --ignored --nocapture`
    #[test]
    #[ignore = "timing harness"]
    fn timing_enumeration_and_scoring() {
        use std::time::Instant;
        let digest = |masks: &[AdjacencyMask]| {
            masks.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, m| {
                (h ^ m.key()).wrapping_mul(0x0100_0000_01b3)
            })
        };
        for n in [5usize, 6] {
            let t = Instant::now();
            let masks = enumerate_unique_dags(n);
            println!(
                "n={n} enumerate: {} dags, digest {:016x}, {:?}",
                masks.len(),
                digest(&masks),
                t.elapsed()
            );
            let vars: Vec<_> = (0..u32::try_from(n).unwrap()).map(VariableId::from_raw).collect();
            let prior = GraphPrior::bernoulli_edges(0.3).unwrap();
            let t = Instant::now();
            let mut acc = 0.0;
            let mut dags = 0usize;
            for m in &masks {
                if let Some(lp) = crate::graph_posterior::log_prior_mask(m, n, &prior, &vars) {
                    acc += lp;
                    dags += 1;
                }
            }
            println!(
                "n={n} log_prior_mask over all: {dags} valid, sum {acc:.6}, {:?}",
                t.elapsed()
            );
        }
    }

    #[test]
    #[ignore = "timing harness"]
    fn timing_exact_run() {
        use std::time::Instant;
        for n in [5usize, 6] {
            let mut b = CausalSchemaBuilder::new();
            for i in 0..n {
                b.add_variable(
                    format!("v{i}"),
                    ValueType::Continuous,
                    SmallRoleSet::from_hint(RoleHint::Context),
                    None,
                    None,
                    MeasurementSpec::default(),
                )
                .unwrap();
            }
            let schema = b.build().unwrap();
            let vars: Vec<_> = (0..u32::try_from(n).unwrap()).map(VariableId::from_raw).collect();
            let mut rng = antecedent_core::CausalRng::from_seed(11);
            let rows = 300;
            let mut cols_v: Vec<Vec<f64>> = vec![vec![0.0; rows]; n];
            for r in 0..rows {
                for c in 0..n {
                    let prev = if c > 0 { 0.7 * cols_v[c - 1][r] } else { 0.0 };
                    cols_v[c][r] = prev + rng.next_f64() - 0.5;
                }
            }
            let cols: Vec<_> = cols_v
                .into_iter()
                .enumerate()
                .map(|(i, v)| {
                    OwnedColumn::Float64(
                        Float64Column::new(vars[i], Arc::from(v), ValidityBitmap::all_valid(rows))
                            .unwrap(),
                    )
                })
                .collect();
            let data =
                TabularData::new(OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap());
            let ctx = ExecutionContext::production(1, 4);
            let t = Instant::now();
            let post = ExactDagPosterior::new()
                .run_kernel(
                    &data,
                    &vars,
                    &GraphPrior::bernoulli_edges(0.3).unwrap(),
                    GraphScoreFamily::GaussianBic,
                    &mut DiscoveryWorkspace::default(),
                    &ctx,
                )
                .unwrap();
            let dig = post.weights().iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, w| {
                (h ^ w.to_bits()).wrapping_mul(0x0100_0000_01b3)
            });
            let edig = post.edge_marginals().iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, w| {
                (h ^ w.to_bits()).wrapping_mul(0x0100_0000_01b3)
            });
            println!(
                "n={n} run: {} graphs, weights {dig:016x}, edges {edig:016x}, {:?}",
                post.weights().len(),
                t.elapsed()
            );
        }
    }
}
