//! Order MCMC for DAG posteriors.
//!
//! State = topological order + forward-edge subset. Proposals: adjacent
//! transposition (reorienting the skeleton) and forward-edge flips.
//!
//! The Metropolis target is the DAG posterior on graphs, not the order-augmented
//! joint: each candidate score is corrected by `log|# topological orders|` so
//! DAGs with more linear extensions are not over-weighted.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{CausalRng, ExecutionContext, StreamDomain, VariableId};
use antecedent_data::TabularData;
use antecedent_state::GraphScoreFamily;

use crate::adjacency_mask::AdjacencyMask;
use crate::engine::DiscoveryWorkspace;
use crate::error::DiscoveryError;
use crate::graph_mcmc::{
    DEFAULT_TEMPERATURES, EQUIVALENCE_WALK_MIN_NODES, EQUIVALENCE_WALK_PROBABILITY,
    FinishMaskPosterior, GraphMcmcSchedule, MaskAccept, MaskCancel, MaskChain, MaskChainPlan,
    accept_covered_reversal, propose_covered_reversal, reversed_edge, run_parallel_mask_chains,
    run_tempered_mask_chain, tempering_ladder, validate_temperatures,
};
use crate::graph_posterior::{
    GraphPosterior, GraphPosteriorEngine, GraphPrior, GraphPriorTable, n_directed_edges,
};
use crate::graph_score::{
    ChainTarget, NodeTerms, ScoredTarget, SharedTarget, initial_scored_mask, tabular_score_data,
};
use crate::structure_mcmc::StructureMcmc;

/// Work and memory budget of the topological-order count: the most states of its subset dynamic
/// program (one `u64` count per subset of the nodes, so 512 KiB, and `n * 2^n` transitions per
/// scored proposal) that order MCMC is willing to run per step.
pub(crate) const ORDER_DP_MAX_STATES: usize = 64 * 1024;

/// The most nodes whose subset DP fits [`ORDER_DP_MAX_STATES`]: `floor(log2(budget))`.
///
/// A graph on more nodes is sampled by structure MCMC instead (see [`OrderMcmc::run`]).
#[must_use]
pub(crate) const fn order_dp_max_nodes() -> usize {
    (usize::BITS - 1 - ORDER_DP_MAX_STATES.leading_zeros()) as usize
}

/// Order MCMC over topological orders and compatible forward edges.
///
/// The topological-order correction is memoized by DAG. On a cache miss, count each weakly
/// connected component by subset dynamic programming and multiply by the ways to interleave their
/// orders. A connected `n`-node DAG needs `2^n` states. Above the budget of `ORDER_DP_MAX_STATES`
/// states for that worst case, [`StructureMcmc`] takes over with the same schedule, temperatures and
/// diagnostics gate; the posterior is tagged `order_mcmc_via_structure_mcmc` and its diagnostics
/// carry a note saying so. Cap the parents of any node with
/// `GraphPrior::constraints.max_parents`.
///
/// Above eight variables a quarter of the iterations instead reverse a uniformly chosen covered
/// edge and exchange the two endpoints in the order (a deterministic partner of the reversal,
/// valid when the tail has no child between the two), accepted with the Metropolis–Hastings
/// ratio of the move. The reversal stays inside the Markov equivalence class, so the
/// orientation of an edge the data leave open is walked at the acceptance of a plateau rather
/// than waiting for a transposition that happens to separate the two nodes by no child.
///
/// The order move set also relocates a uniformly chosen node to a uniformly chosen position
/// (`from` and `to` independent and uniform, so the move and its inverse are equally likely and
/// the proposal is symmetric). It replaces part of the adjacent transpositions above eight
/// variables, where an order space of `n!` states is crossed too slowly by single-place moves.
///
/// Every chain runs replicas at the inverse temperatures of [`Self::temperatures`] and exchanges
/// them (parallel tempering), which carries chains across the local modes single-step moves
/// cannot leave; only the replica at temperature 1 is recorded. The order-modular prior is
/// corrected, not tempered away: the tempered family is `(exp(score) / |orders|)^beta`.
#[derive(Clone, Debug)]
pub struct OrderMcmc {
    /// Number of chains (≥ 2 for R-hat).
    pub n_chains: u32,
    /// Warmup draws discarded per chain.
    pub n_warmup: u32,
    /// Post-warmup draws retained per chain (before thinning).
    pub n_draws: u32,
    /// Keep every `thin`-th post-warmup draw.
    pub thin: u32,
    /// When true (default), refuse if [`crate::graph_posterior::allows_graph_posterior`] fails.
    pub require_diagnostics_gate: bool,
    /// Inverse-temperature ladder of the replicas in every chain: `1 = b_0 > b_1 > ... > 0`
    /// (default `[1, 1/2, 1/4, 1/8]`, run as a denser eight-replica ladder from nine variables on;
    /// `[1]` is a single untempered chain).
    pub temperatures: Vec<f64>,
}

impl Default for OrderMcmc {
    fn default() -> Self {
        Self::new()
    }
}

impl OrderMcmc {
    /// Default sampler.
    #[must_use]
    pub fn new() -> Self {
        Self {
            n_chains: 4,
            n_warmup: 500,
            n_draws: 1000,
            thin: 1,
            require_diagnostics_gate: true,
            temperatures: DEFAULT_TEMPERATURES.to_vec(),
        }
    }

    /// Set the inverse-temperature ladder (validated when the sampler runs).
    #[must_use]
    pub fn with_temperatures(mut self, temperatures: impl Into<Vec<f64>>) -> Self {
        self.temperatures = temperatures.into();
        self
    }

    /// Configure chain lengths.
    #[must_use]
    pub fn with_schedule(mut self, n_chains: u32, n_warmup: u32, n_draws: u32, thin: u32) -> Self {
        let s = GraphMcmcSchedule::normalize(n_chains, n_warmup, n_draws, thin);
        self.n_chains = s.n_chains;
        self.n_warmup = s.n_warmup;
        self.n_draws = s.n_draws;
        self.thin = s.thin;
        self
    }

    /// Enable / disable the multi-chain diagnostics publish gate.
    #[must_use]
    pub fn with_diagnostics_gate(mut self, require: bool) -> Self {
        self.require_diagnostics_gate = require;
        self
    }

    fn schedule(&self) -> GraphMcmcSchedule {
        GraphMcmcSchedule {
            n_chains: self.n_chains,
            n_warmup: self.n_warmup,
            n_draws: self.n_draws,
            thin: self.thin,
        }
    }

    /// Sample a graph whose topological-order subset DP exceeds [`ORDER_DP_MAX_STATES`] with
    /// structure MCMC under this sampler's schedule, temperatures and diagnostics gate.
    fn run_via_structure_mcmc(
        &self,
        (data, variables, prior, score_family): (
            &TabularData,
            &[VariableId],
            &GraphPrior,
            GraphScoreFamily,
        ),
        workspace: &mut DiscoveryWorkspace,
        ctx: &ExecutionContext,
    ) -> Result<GraphPosterior, DiscoveryError> {
        let mut routed = StructureMcmc::new();
        routed.n_chains = self.n_chains;
        routed.n_warmup = self.n_warmup;
        routed.n_draws = self.n_draws;
        routed.thin = self.thin;
        routed.require_diagnostics_gate = self.require_diagnostics_gate;
        routed.temperatures.clone_from(&self.temperatures);
        let mut posterior = routed
            .run_kernel(data, variables, prior, score_family, workspace, ctx)?
            .with_algorithm("order_mcmc_via_structure_mcmc");
        posterior.push_note(format!(
            "order MCMC subset DP exceeds its work budget at {} nodes; sampled with structure MCMC",
            variables.len()
        ));
        Ok(posterior)
    }

    /// Run order MCMC.
    ///
    /// # Errors
    ///
    /// Data/score failures or diagnostics gate refusal.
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
            return Err(DiscoveryError::unsupported("order MCMC requires at least one variable"));
        }
        if !matches!(score_family, GraphScoreFamily::GaussianBic | GraphScoreFamily::LaplaceBic) {
            return Err(DiscoveryError::unsupported(
                "order MCMC supports the Gaussian and Laplace BIC scores only",
            ));
        }
        let schedule = self.schedule();
        schedule.require_min_chains(2, "order MCMC requires at least 2 chains for R-hat")?;
        if n > order_dp_max_nodes() {
            return self.run_via_structure_mcmc(
                (data, variables, prior, score_family),
                workspace,
                ctx,
            );
        }
        validate_temperatures(&self.temperatures)?;
        let ladder = tempering_ladder(&self.temperatures, n);

        let score_data = tabular_score_data(data, variables)?;
        let (initial_mask, initial_score) =
            initial_scored_mask(n, &score_data, score_family, prior, variables)?;
        let prior_table = GraphPriorTable::new(n, prior, variables);
        let mut initial_order = Vec::with_capacity(n);
        while initial_order.len() < n {
            let next = (0..n)
                .find(|node| {
                    !initial_order.contains(node)
                        && (0..n).all(|parent| {
                            parent == *node
                                || !initial_mask.has_edge(n, parent, *node)
                                || initial_order.contains(&parent)
                        })
                })
                .expect("validated required-edge DAG has a topological order");
            initial_order.push(next);
        }
        let initial_score = initial_score - log_topological_order_count(&initial_mask, n);

        let (n_chains, n_warmup, n_draws, thin) = schedule.as_usize();
        let n_params = n_directed_edges(n);

        let (sample_masks, rejected, scores, chains_moved) =
            run_parallel_mask_chains(ctx, n_chains, n_draws, n_params, |chain, inner| {
                let mut rng = inner.rng.stream_for(StreamDomain::McmcOrder, chain as u64);
                let target = SharedTarget(std::rc::Rc::new(std::cell::RefCell::new(
                    ScoredTarget::new(n, &score_data, score_family, &prior_table),
                )));
                // The replicas of one chain share the memo of the order counts, as they share
                // the score cache: the count is a function of the graph alone.
                let counts = SharedOrderCounts::default();
                // The first chain starts at the required-edge graph; every other chain at an
                // overdispersed draw (a random compatible order and prior-rate forward edges), so
                // chains that have not crossed between the posterior's modes disagree and the
                // gate's R-hat sees it, instead of agreeing from one shared start.
                let (start_order, start_mask, start_score) = if chain == 0 {
                    (initial_order.clone(), initial_mask.clone(), initial_score)
                } else {
                    overdispersed_start(n, &initial_mask, prior, &mut target.clone(), &mut rng)
                        .unwrap_or_else(|| {
                            (initial_order.clone(), initial_mask.clone(), initial_score)
                        })
                };
                let mut replicas: Vec<_> = ladder
                    .iter()
                    .map(|_| OrderWalker {
                        n,
                        target: target.clone(),
                        order: start_order.clone(),
                        mask: start_mask.clone(),
                        cur: start_score,
                        pending_order: start_order.clone(),
                        pending_mask: start_mask.clone(),
                        pos_scratch: Vec::with_capacity(n),
                        dp: counts.clone(),
                        terms: NodeTerms::default(),
                        pending_terms: NodeTerms::default(),
                        max_parents: prior.constraints.max_parents,
                    })
                    .collect();
                let run = run_tempered_mask_chain(
                    &MaskChainPlan { chain_index: chain, n_warmup, n_draws, thin, n_params },
                    inner,
                    &mut rng,
                    &mut replicas,
                    &ladder,
                )?;
                Ok(run)
            })?;
        if ctx.cancellation.is_cancelled() {
            return Err(DiscoveryError::Cancelled);
        }

        let param_edges: Vec<(usize, usize)> =
            (0..n).flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j))).collect();
        FinishMaskPosterior {
            n,
            schedule: &schedule,
            scores: &scores,
            sample_masks: &sample_masks,
            rejected,
            n_params,
            chains_moved,
            param_edges: &param_edges,
            require_gate: self.require_diagnostics_gate,
            refuse_msg: "order MCMC diagnostics gate refused posterior",
            empty_msg: "order MCMC produced no samples",
        }
        .run()
    }
}

impl GraphPosteriorEngine for OrderMcmc {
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

/// One order-MCMC replica. `target` is the log target of a mask before the topological-order
/// correction: BIC + log prior in a run, and whatever a test needs to isolate the kernel.
struct OrderWalker<T> {
    n: usize,
    target: T,
    order: Vec<usize>,
    mask: AdjacencyMask,
    cur: f64,
    pending_order: Vec<usize>,
    pending_mask: AdjacencyMask,
    pos_scratch: Vec<usize>,
    /// The subset DP's buffers and the memo of its results, shared by the replicas of a chain.
    dp: SharedOrderCounts,
    /// Per-node terms of `mask` and of the last scored proposal: a move rescores only the
    /// nodes whose parents it changes.
    terms: NodeTerms,
    pending_terms: NodeTerms,
    /// The prior's cap on the parents of any node, which the edge move respects by exchange.
    max_parents: Option<usize>,
}

impl<T: ChainTarget> OrderWalker<T> {
    /// Metropolis–Hastings step that reverses a uniformly chosen covered edge `x -> y` and
    /// swaps `x` and `y` in the order, at inverse temperature `beta`.
    ///
    /// A node between `x` and `y` in the order is neither a parent of `y` (those are `x` and the
    /// parents of `x`, which precede `x`) nor a parent of `x`; it may only be a child of `x`,
    /// which the swap would put before its parent, so such a state is left as it is. The swap is
    /// its own inverse, and no child of `y` lies between the two, so the reverse move exists
    /// exactly when the forward one does and the proposal ratio is the ratio of covered counts.
    fn reverse_covered_edge(&mut self, beta: f64, rng: &mut CausalRng) {
        let Some((x, y, covered)) = propose_covered_reversal(&self.mask, self.n, rng) else {
            return;
        };
        fill_position_map(&self.order, &mut self.pos_scratch);
        let (a, b) = (self.pos_scratch[x], self.pos_scratch[y]);
        debug_assert!(a < b, "an edge points forward in the order");
        if a >= b || self.order[a + 1..b].iter().any(|&z| self.mask.has_edge(self.n, x, z)) {
            return;
        }
        let proposal = reversed_edge(&self.mask, self.n, x, y);
        // Reversing a covered edge keeps the graph acyclic (it follows the swapped order).
        let Some(score) = self
            .target
            .score_dag_reusing(&proposal, &self.terms, &mut self.pending_terms)
            .map(|score| score - self.dp.log_count(&proposal, self.n))
        else {
            return;
        };
        if accept_covered_reversal((beta, self.cur, score), covered, &proposal, self.n, rng) {
            self.order.swap(a, b);
            self.mask = proposal;
            self.cur = score;
            std::mem::swap(&mut self.terms, &mut self.pending_terms);
        }
    }
}

impl<T: ChainTarget> MaskChain for OrderWalker<T> {
    type Sample = AdjacencyMask;

    fn current_score(&self) -> f64 {
        self.cur
    }

    fn accept_policy(&self) -> MaskAccept {
        // A non-finite score is an invalid proposal. A Metropolis rejection of a finite
        // score is not counted.
        MaskAccept::FiniteOnlyCounted
    }

    fn cancel_policy(&self) -> MaskCancel {
        MaskCancel::Break
    }

    fn exact_move(&mut self, rng: &mut CausalRng, beta: f64) -> bool {
        if self.n >= EQUIVALENCE_WALK_MIN_NODES && rng.next_f64() < EQUIVALENCE_WALK_PROBABILITY {
            self.reverse_covered_edge(beta, rng);
            return true;
        }
        false
    }

    fn propose(&mut self, rng: &mut CausalRng) -> u64 {
        self.pending_mask = propose_order(
            &self.order,
            &self.mask,
            self.n,
            rng,
            &mut self.pending_order,
            &mut self.pos_scratch,
            self.max_parents,
        );
        0
    }

    fn proposed_score(&mut self) -> Option<f64> {
        // Every proposal points its edges forward in `pending_order`, so it is a DAG.
        self.target
            .score_dag_reusing(&self.pending_mask, &self.terms, &mut self.pending_terms)
            .map(|score| score - self.dp.log_count(&self.pending_mask, self.n))
    }

    fn commit(&mut self, score: f64) {
        self.order.clone_from(&self.pending_order);
        self.mask = self.pending_mask.clone();
        self.cur = score;
        std::mem::swap(&mut self.terms, &mut self.pending_terms);
    }

    fn sample(&self) -> AdjacencyMask {
        self.mask.clone()
    }
}

/// An overdispersed starting state for one chain: a uniformly random topological order of the
/// required edges, then each further forward edge with the prior's inclusion rate (one half under
/// the uniform prior) while its child is under the parent cap. `None` when the draw has no finite
/// score (a forbidden edge, a tier), and the chain then starts at the required-edge graph.
fn overdispersed_start<T: ChainTarget>(
    n: usize,
    required: &AdjacencyMask,
    prior: &GraphPrior,
    target: &mut T,
    rng: &mut CausalRng,
) -> Option<(Vec<usize>, AdjacencyMask, f64)> {
    let mut order = Vec::with_capacity(n);
    while order.len() < n {
        let ready: Vec<usize> = (0..n)
            .filter(|node| {
                !order.contains(node)
                    && (0..n).all(|p| {
                        p == *node || !required.has_edge(n, p, *node) || order.contains(&p)
                    })
            })
            .collect();
        order.push(ready[crate::indexing::bounded_index(rng.next_u64(), ready.len())]);
    }
    let rate = prior.edge_inclusion.unwrap_or(0.5);
    let cap = prior.constraints.max_parents.unwrap_or(n);
    let mut mask = required.clone();
    for (k, &child) in order.iter().enumerate() {
        for &parent in &order[..k] {
            let parents = (0..n).filter(|&p| mask.has_edge(n, p, child)).count();
            if !mask.has_edge(n, parent, child) && parents < cap && rng.next_f64() < rate {
                mask.set_edge(n, parent, child, true);
            }
        }
    }
    let score = target.score(&mask)? - log_topological_order_count(&mask, n);
    score.is_finite().then_some((order, mask, score))
}

fn propose_order(
    order: &[usize],
    mask: &AdjacencyMask,
    n: usize,
    rng: &mut CausalRng,
    new_order: &mut Vec<usize>,
    pos: &mut Vec<usize>,
    max_parents: Option<usize>,
) -> AdjacencyMask {
    new_order.clear();
    new_order.extend_from_slice(order);
    let mut new_mask = mask.clone();
    let u = rng.next_f64();
    // Above the equivalence-walk size a share of the transpositions becomes node relocations:
    // an adjacent transposition moves an order by one place, so over `n!` orders it is a slow
    // random walk, while a relocation moves one node anywhere and reshapes the order at once.
    let relocate = n >= EQUIVALENCE_WALK_MIN_NODES;
    let (adjacent_below, relocate_below, swap_below) =
        if relocate { (0.2, 0.45, 0.55) } else { (0.35, 0.35, 0.55) };
    if u < adjacent_below && n >= 2 {
        let k = crate::indexing::bounded_index(rng.next_u64(), n - 1);
        new_order.swap(k, k + 1);
        new_mask = reorient_skeleton(mask, new_order, n, pos);
    } else if relocate && u < relocate_below {
        let from = crate::indexing::bounded_index(rng.next_u64(), n);
        let to = crate::indexing::bounded_index(rng.next_u64(), n);
        if from != to {
            let node = new_order.remove(from);
            new_order.insert(to, node);
            new_mask = reorient_skeleton(mask, new_order, n, pos);
        }
    } else if u < swap_below && n >= 3 {
        let a = crate::indexing::bounded_index(rng.next_u64(), n);
        let b = crate::indexing::bounded_index(rng.next_u64(), n);
        if a != b {
            new_order.swap(a, b);
            new_mask = reorient_skeleton(mask, new_order, n, pos);
        }
    } else {
        let a = crate::indexing::bounded_index(rng.next_u64(), n);
        let b = crate::indexing::bounded_index(rng.next_u64(), n);
        if a != b {
            fill_position_map(new_order, pos);
            let (from, to) = if pos[a] < pos[b] { (a, b) } else { (b, a) };
            let on = new_mask.has_edge(n, from, to);
            new_mask.set_edge(n, from, to, !on);
            // Adding a parent to a node already at the cap exchanges one of its parents, chosen
            // uniformly, for the new one. The reverse of the exchange is the same move from the
            // other state (the node is at the cap in both), so the proposal stays symmetric; a
            // flip that would only exceed the cap was always rejected, which left a capped
            // node's parent set reachable only through a lower-scoring state with one fewer.
            if !on && let Some(cap) = max_parents {
                let parents: Vec<usize> =
                    (0..n).filter(|&p| p != from && mask.has_edge(n, p, to)).collect();
                if parents.len() >= cap && !parents.is_empty() {
                    let out =
                        parents[crate::indexing::bounded_index(rng.next_u64(), parents.len())];
                    new_mask.set_edge(n, out, to, false);
                }
            }
        }
    }
    new_mask
}

fn fill_position_map(order: &[usize], pos: &mut Vec<usize>) {
    pos.clear();
    pos.resize(order.len(), 0);
    for (p, &node) in order.iter().enumerate() {
        pos[node] = p;
    }
}

fn reorient_skeleton(
    mask: &AdjacencyMask,
    order: &[usize],
    n: usize,
    pos: &mut Vec<usize>,
) -> AdjacencyMask {
    fill_position_map(order, pos);
    let mut out = AdjacencyMask::EMPTY;
    for a in 0..n {
        for b in a + 1..n {
            if mask.has_edge(n, a, b) || mask.has_edge(n, b, a) {
                let (from, to) = if pos[a] < pos[b] { (a, b) } else { (b, a) };
                out.set_edge(n, from, to, true);
            }
        }
    }
    out
}

/// `ln` of the number of linear extensions of the DAG `mask`: a `2^n`-state subset DP, so the
/// per-step cost of order MCMC grows as `n * 2^n`; callers keep `n` within
/// [`order_dp_max_nodes`].
///
/// The counts are `u64` and saturate. A partial count never exceeds `n!`, which fits a `u64` up to
/// `n = 20`, so the count is exact for every `n` the budget allows (`n <= order_dp_max_nodes()`)
/// and the values are the same ones the sampler has always used.
fn log_topological_order_count(mask: &AdjacencyMask, n: usize) -> f64 {
    OrderCountScratch::default().log_count(mask, n)
}

/// The buffers of [`log_topological_order_count`], kept so each count reuses them, and a memo of
/// the counts already made. The values are those of the one-shot function: the table is zeroed
/// before every count, and a memoized value is the `f64` an earlier count of the same graph
/// returned.
#[derive(Default)]
struct OrderCountScratch {
    ways: Vec<u64>,
    /// Counts by graph, for graphs on `memo_nodes` nodes.
    memo: std::collections::HashMap<AdjacencyMask, f64>,
    memo_nodes: usize,
}

impl OrderCountScratch {
    fn log_count(&mut self, mask: &AdjacencyMask, n: usize) -> f64 {
        if self.memo_nodes != n {
            self.memo.clear();
            self.memo_nodes = n;
        }
        if let Some(&known) = self.memo.get(mask) {
            return known;
        }
        let Self { ways, memo, .. } = self;
        let value = count_topological_orders(mask, n, ways);
        // The memo holds at most as many graphs as the subset DP has states, which bounds its
        // memory by the same budget; when it is full it starts over, and a graph that is not
        // remembered is counted again.
        if memo.len() >= ORDER_DP_MAX_STATES {
            memo.clear();
        }
        memo.insert(mask.clone(), value);
        value
    }
}

/// An [`OrderCountScratch`] the replicas of one chain share.
#[derive(Clone, Default)]
struct SharedOrderCounts(std::rc::Rc<std::cell::RefCell<OrderCountScratch>>);

impl SharedOrderCounts {
    fn log_count(&self, mask: &AdjacencyMask, n: usize) -> f64 {
        self.0.borrow_mut().log_count(mask, n)
    }
}

fn count_topological_orders(mask: &AdjacencyMask, n: usize, ways: &mut Vec<u64>) -> f64 {
    const MAX_NODES: usize = order_dp_max_nodes();
    debug_assert!(n <= MAX_NODES, "the subset DP is bounded by its state budget");
    if n < 2 {
        return 0.0;
    }
    let mut parents = [0; MAX_NODES];
    let mut neighbors = [0; MAX_NODES];
    for bit in mask.set_bits() {
        let bit = bit as usize;
        let from = bit / (n - 1);
        let to = bit % (n - 1);
        let to = to + usize::from(to >= from);
        parents[to] |= 1 << from;
        neighbors[from] |= 1 << to;
        neighbors[to] |= 1 << from;
    }
    let all = (1usize << n) - 1;
    let mut remaining = all;
    let mut placed = 0;
    let mut count = 1u64;
    let mut local_index = [0; MAX_NODES];
    let mut local_parents = [0; MAX_NODES];
    while remaining != 0 {
        let mut frontier = remaining & remaining.wrapping_neg();
        let mut component = frontier;
        while frontier != 0 {
            let node = frontier.trailing_zeros() as usize;
            frontier &= frontier - 1;
            let undiscovered = neighbors[node] & !component;
            component |= undiscovered;
            frontier |= undiscovered;
        }
        if component == all {
            return (count_subset_orders(&parents[..n], ways).max(1) as f64).ln();
        }
        remaining &= !component;
        let size = component.count_ones() as usize;
        if size > 1 {
            let mut members = component;
            for local in &mut local_index[..size] {
                *local = members.trailing_zeros() as usize;
                members &= members - 1;
            }
            for (local, &node) in local_index[..size].iter().enumerate() {
                local_parents[local] = local_index[..size]
                    .iter()
                    .enumerate()
                    .filter(|&(_, &parent)| parents[node] & (1 << parent) != 0)
                    .fold(0, |mask, (parent, _)| mask | (1 << parent));
            }
            count *= count_subset_orders(&local_parents[..size], ways);
        }
        // Insert this component's ordered vertices into the already ordered ones.
        // Through 16 nodes the final product is bounded by 16!, with room for
        // every intermediate product in the integer binomial recurrence as well.
        let interleavings = (1..=size).fold(1u64, |c, i| c * (placed + i) as u64 / i as u64);
        count *= interleavings;
        placed += size;
    }
    (count.max(1) as f64).ln()
}

fn count_subset_orders(parents: &[usize], ways: &mut Vec<u64>) -> u64 {
    let states = 1usize << parents.len();
    ways.clear();
    ways.resize(states, 0);
    ways[0] = 1;
    for placed in 0..states {
        let w = ways[placed];
        if w == 0 {
            continue;
        }
        let mut open = !placed & (states - 1);
        while open != 0 {
            let node = open.trailing_zeros() as usize;
            open &= open - 1;
            if parents[node] & !placed == 0 {
                let next = placed | (1 << node);
                ways[next] = ways[next].saturating_add(w);
            }
        }
    }
    ways[states - 1]
}

#[cfg(test)]
mod tests {
    use super::*;

    use antecedent_data::TabularData;

    use crate::adjacency_mask::set_edge;
    use crate::graph_posterior::GraphPrior;

    #[test]
    #[ignore = "timing harness: timing and exact replay of order-count cache misses"]
    fn order_count_benchmark() {
        use antecedent_core::{CanonicalWriter, SemanticDigest};
        use std::{hint::black_box, time::Instant};

        let n = 16;
        let chain = |ends: &[usize]| {
            (1..n)
                .filter(|to| !ends.contains(to))
                .fold(AdjacencyMask::EMPTY, |mask, to| set_edge(mask, n, to - 1, to, true))
        };
        let empty = AdjacencyMask::EMPTY;
        let split = chain(&[8]);
        let connected = chain(&[]);
        let mut scratch = OrderCountScratch::default();
        for (case, graph) in [("empty", empty), ("split", split), ("connected", connected)] {
            for round in 0..8 {
                let mut bits = Vec::with_capacity(40);
                let start = Instant::now();
                for _ in 0..40 {
                    scratch.memo.clear();
                    bits.push(black_box(scratch.log_count(black_box(&graph), n)));
                }
                let elapsed = start.elapsed().as_nanos();
                let mut record = CanonicalWriter::new("antecedent.bench.order_count");
                record.reals(&bits);
                let digest = SemanticDigest::from_bytes(record.finish());
                println!("ORDER_COUNT {case} {round} {elapsed} {digest}");
            }
        }
    }

    #[test]
    fn component_order_counts_match_the_full_subset_dp() {
        let n = 5;
        let edges = (0..n).flat_map(|i| (i + 1..n).map(move |j| (i, j))).collect::<Vec<_>>();
        let mut component_scratch = Vec::new();
        let mut full_scratch = Vec::new();
        for graph in 0..1usize << edges.len() {
            let mut mask = AdjacencyMask::EMPTY;
            let mut parents = [0; 5];
            for (edge, &(from, to)) in edges.iter().enumerate() {
                if graph & (1 << edge) != 0 {
                    mask = set_edge(mask, n, from, to, true);
                    parents[to] |= 1 << from;
                }
            }
            let expected = (count_subset_orders(&parents, &mut full_scratch) as f64).ln();
            assert_eq!(
                count_topological_orders(&mask, n, &mut component_scratch).to_bits(),
                expected.to_bits()
            );
        }
    }

    #[test]
    fn topological_order_count_matches_known_dags() {
        let n = 3;
        // Empty DAG: all 3! = 6 orders.
        assert!(
            (log_topological_order_count(&AdjacencyMask::EMPTY, n) - (6.0f64).ln()).abs() < 1e-12
        );
        // Chain 0→1→2: unique order.
        let chain = set_edge(set_edge(AdjacencyMask::EMPTY, n, 0, 1, true), n, 1, 2, true);
        assert!((log_topological_order_count(&chain, n) - 0.0).abs() < 1e-12);
        // V-structure 0→2←1: two orders (0 before 1, or 1 before 0).
        let v = set_edge(set_edge(AdjacencyMask::EMPTY, n, 0, 2, true), n, 1, 2, true);
        assert!((log_topological_order_count(&v, n) - (2.0f64).ln()).abs() < 1e-12);
    }

    /// The walker's reused DP buffers give the one-shot count bit for bit, whatever the
    /// previous mask or node count left in them.
    #[test]
    fn reused_order_count_scratch_matches_the_one_shot_count() {
        let mut scratch = OrderCountScratch::default();
        let masks = [
            (5, set_edge(set_edge(AdjacencyMask::EMPTY, 5, 0, 1, true), 5, 1, 2, true)),
            (3, AdjacencyMask::EMPTY),
            (5, set_edge(set_edge(AdjacencyMask::EMPTY, 5, 0, 4, true), 5, 3, 4, true)),
            (4, set_edge(AdjacencyMask::EMPTY, 4, 2, 0, true)),
            (5, AdjacencyMask::EMPTY),
        ];
        for (n, mask) in masks {
            let reused = scratch.log_count(&mask, n);
            let fresh = log_topological_order_count(&mask, n);
            assert_eq!(reused.to_bits(), fresh.to_bits(), "n={n}");
            // A second ask is answered from the memo with the same bits.
            assert_eq!(scratch.log_count(&mask, n).to_bits(), fresh.to_bits(), "n={n}");
        }
    }

    #[test]
    fn the_subset_dp_budget_sets_the_node_count_it_serves() {
        let max = order_dp_max_nodes();
        assert!(1usize << max <= ORDER_DP_MAX_STATES);
        assert!(1usize << (max + 1) > ORDER_DP_MAX_STATES);
        // The sampler has always served sixteen nodes; the budget is not below that.
        assert!(max >= 16, "{max}");
    }

    /// The order kernel with its `log |orders|` correction and replica exchange, with the data
    /// removed: the target is the uniform prior on rooted forests (at most one parent per node),
    /// whose edge-count law is exact. Without the correction the DAGs with many topological
    /// orders are over-weighted and the law is off; a wrong exchange rule shifts it too.
    #[test]
    fn prior_only_tempered_chain_follows_the_rooted_forest_law_on_ten_nodes() {
        let n = 10;
        let table = crate::test_tables::rooted_forest_prior_table(n);
        let ctx = ExecutionContext::for_tests(31);
        let (draws, thin) = (6_000usize, 5usize);
        let n_params = n_directed_edges(n);
        let ladder = [1.0, 0.5];
        let (samples, _, _, _) =
            run_parallel_mask_chains(&ctx, 4, draws, n_params, |chain, inner| {
                let mut rng = inner.rng.stream_for(StreamDomain::McmcOrder, chain as u64);
                let mut replicas: Vec<_> = ladder
                    .iter()
                    .map(|_| OrderWalker {
                        n,
                        target: crate::test_tables::PriorOnlyTarget(&table),
                        order: (0..n).collect(),
                        mask: AdjacencyMask::EMPTY,
                        cur: -log_topological_order_count(&AdjacencyMask::EMPTY, n),
                        pending_order: (0..n).collect(),
                        pending_mask: AdjacencyMask::EMPTY,
                        pos_scratch: Vec::with_capacity(n),
                        dp: SharedOrderCounts::default(),
                        terms: NodeTerms::default(),
                        pending_terms: NodeTerms::default(),
                        // The forest law caps every node at one parent: the parent exchange
                        // runs at every capped flip, so the exact law checks it too.
                        max_parents: Some(1),
                    })
                    .collect();
                let plan = MaskChainPlan {
                    chain_index: chain,
                    n_warmup: 5_000,
                    n_draws: draws,
                    thin,
                    n_params,
                };
                let run = run_tempered_mask_chain(&plan, inner, &mut rng, &mut replicas, &ladder)?;
                Ok(run)
            })
            .unwrap();
        crate::test_tables::assert_rooted_forest_law(
            n,
            &samples,
            600,
            &[(0, 1), (4, 7), (9, 8), (8, 9), (9, 0)],
        );
    }

    /// Every proposal at ten nodes (relocations included) is a permutation of the order and a
    /// mask whose edges all point forward in it, and proposals change every position of
    /// the order. The prior-only law test above then checks the invariance of the whole
    /// move set, since at ten nodes it proposes relocations.
    #[test]
    fn order_proposals_keep_the_mask_compatible_with_the_order() {
        let n = 10;
        let mut rng = antecedent_core::CausalRng::from_seed(5);
        let (mut order, mut mask) = ((0..n).collect::<Vec<_>>(), AdjacencyMask::EMPTY);
        let (mut proposed, mut pos) = (Vec::new(), Vec::new());
        let mut moved_to = [false; 10];
        for _ in 0..4_000 {
            let new_mask = propose_order(&order, &mask, n, &mut rng, &mut proposed, &mut pos, None);
            let mut sorted = proposed.clone();
            sorted.sort_unstable();
            assert_eq!(sorted, (0..n).collect::<Vec<_>>());
            fill_position_map(&proposed, &mut pos);
            for i in 0..n {
                for j in 0..n {
                    assert!(!new_mask.has_edge(n, i, j) || pos[i] < pos[j]);
                }
            }
            for p in (0..n).filter(|&p| proposed[p] != order[p]) {
                moved_to[p] = true;
            }
            (order, mask) = (proposed.clone(), new_mask);
        }
        assert!(moved_to.iter().all(|&m| m), "{moved_to:?}");
    }

    /// Past the subset-DP budget the sampler hands the graph to structure MCMC instead of
    /// refusing it, and says so on the posterior and in its diagnostics.
    #[test]
    fn a_graph_beyond_the_subset_dp_budget_is_sampled_by_structure_mcmc() {
        let n = order_dp_max_nodes() + 1;
        let mut source = antecedent_core::CausalRng::from_seed(13);
        let cols: Vec<Vec<f64>> =
            (0..n).map(|_| (0..60).map(|_| source.next_f64() * 2.0 - 1.0).collect()).collect();
        let names: Vec<String> = (0..n).map(|i| format!("v{i}")).collect();
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let data = crate::test_tables::continuous_table(&refs, cols);
        let vars: Vec<_> =
            (0..n).map(|i| VariableId::from_raw(u32::try_from(i).unwrap())).collect();
        let post = OrderMcmc::new()
            .with_schedule(2, 0, 12, 1)
            .with_diagnostics_gate(false)
            .run_kernel(
                &data,
                &vars,
                &GraphPrior::uniform(),
                GraphScoreFamily::GaussianBic,
                &mut DiscoveryWorkspace::default(),
                &ExecutionContext::for_tests(1),
            )
            .unwrap();
        assert_eq!(post.n_vars(), n);
        assert_eq!(post.algorithm().map(|a| &**a), Some("order_mcmc_via_structure_mcmc"));
        assert!(
            post.diagnostics().notes.iter().any(|note| {
                note.contains("subset DP exceeds its work budget")
                    && note.contains("sampled with structure MCMC")
            }),
            "{:?}",
            post.diagnostics().notes
        );
        assert!(post.atoms().iter().all(|mask| crate::adjacency_mask::mask_is_dag(mask, n)));
    }

    fn chain_data(n_rows: usize) -> (TabularData, Vec<VariableId>) {
        let mut rng = antecedent_core::CausalRng::from_seed(3);
        let mut a = vec![0.0; n_rows];
        let mut bb = vec![0.0; n_rows];
        let mut c = vec![0.0; n_rows];
        for i in 0..n_rows {
            a[i] = rng.next_f64() * 2.0 - 1.0;
            bb[i] = 1.6 * a[i] + 0.15 * (rng.next_f64() * 2.0 - 1.0);
            c[i] = 1.3 * bb[i] + 0.15 * (rng.next_f64() * 2.0 - 1.0);
        }
        let data = crate::test_tables::continuous_table(&["a", "b", "c"], vec![a, bb, c]);
        let vars: Vec<_> = (0..3).map(VariableId::from_raw).collect();
        (data, vars)
    }

    #[test]
    fn order_mcmc_chain_signal() {
        let (data, vars) = chain_data(220);
        // Gate off: a short schedule recovers edge mass but is not intended as a
        // publishable multi-chain run (see the refusal test below).
        let eng = OrderMcmc::new().with_schedule(2, 40, 50, 1).with_diagnostics_gate(false);
        let ctx = ExecutionContext::for_tests(9);
        let mut ws = DiscoveryWorkspace::default();
        let post = eng
            .run_kernel(
                &data,
                &vars,
                &GraphPrior::uniform(),
                GraphScoreFamily::GaussianBic,
                &mut ws,
                &ctx,
            )
            .unwrap();
        let n = 3;
        let sk01 = post.edge_marginals()[1] + post.edge_marginals()[n];
        assert!(sk01 > 0.25, "P(A—B)={sk01}");
        assert!(
            !crate::graph_posterior::allows_graph_posterior(post.diagnostics()),
            "short order-MCMC schedule should not clear the diagnostics bar (ess_bulk={:?}, rhat={:?})",
            post.diagnostics().ess_bulk_min,
            post.diagnostics().rhat_max
        );
    }

    #[test]
    fn order_mcmc_short_schedule_gate_refuses() {
        let (data, vars) = chain_data(220);
        let eng = OrderMcmc::new().with_schedule(2, 40, 50, 1).with_diagnostics_gate(true);
        let ctx = ExecutionContext::for_tests(9);
        let mut ws = DiscoveryWorkspace::default();
        let err = eng
            .run_kernel(
                &data,
                &vars,
                &GraphPrior::uniform(),
                GraphScoreFamily::GaussianBic,
                &mut ws,
                &ctx,
            )
            .unwrap_err();
        assert!(err.to_string().contains("diagnostics gate"), "err={err}");
    }

    #[test]
    fn order_mcmc_counts_forbidden_proposals() {
        let (data, vars) = chain_data(40);
        let mut prior = GraphPrior::uniform();
        prior.constraints.forbidden = std::sync::Arc::from([
            crate::graph_posterior::static_link(&vars, 0, 1),
            crate::graph_posterior::static_link(&vars, 1, 0),
            crate::graph_posterior::static_link(&vars, 0, 2),
            crate::graph_posterior::static_link(&vars, 2, 0),
            crate::graph_posterior::static_link(&vars, 1, 2),
            crate::graph_posterior::static_link(&vars, 2, 1),
        ]);
        let eng = OrderMcmc::new().with_schedule(2, 0, 30, 1).with_diagnostics_gate(false);
        let post = eng
            .run_kernel(
                &data,
                &vars,
                &prior,
                GraphScoreFamily::GaussianBic,
                &mut DiscoveryWorkspace::default(),
                &ExecutionContext::for_tests(3),
            )
            .unwrap();
        assert!(post.rejected_invalid() > 0, "forbidden edges were reported as accepted proposals");
    }
}
