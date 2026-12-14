//! Bounded-lag dynamic Bayesian network posterior search.
//!
//! Template = contemporaneous DAG on `p` variables plus optional lag-`ℓ` edges
//! `i → j` for `ℓ ∈ 1..=max_lag`. Scoring uses Gaussian BIC on the aligned
//! lagged design (`t = max_lag .. T-1`).
//!
//! Exact enumeration is the default while the template count (contemporaneous DAGs times
//! `2^lag_bits`) stays within [`DBN_EXACT_MAX_TEMPLATES`] and the pool holds the byte quote.
//! A larger default template is sampled. A caller who declares a wider exact listing with
//! [`DbnPosterior::with_template_limit`] gets that listing when the product's bytes fit the
//! pool, including a lag mask wider than 64 bits held as a [`LagMask`], and a receipt when
//! the quote does not fit. [`DbnPosterior::force_mcmc`] stays on template MCMC.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::{CausalRng, ExecutionContext, Lag, NodeRef, StreamDomain, VariableId};
use antecedent_data::{TableView, TimeSeriesData};
use antecedent_graph::{
    DenseNodeId, GraphError, MarkedEdge, MiddleMark, TemporalCpdag, TemporalPag,
};
use antecedent_prob::kish_ess;
use antecedent_state::{GraphScoreData, GraphScoreFamily, LocalScoreCache};

use crate::adjacency_mask::{AdjacencyMask, LagMask, mask_is_dag, parents_of};
use crate::error::DiscoveryError;
use crate::exact_enumeration::enumerate_unique_dags;
use crate::graph_mcmc::{MaskAccept, MaskCancel, MaskChain, MaskChainPlan, run_mask_chain};
use crate::graph_posterior::{
    EXACT_ENUM_MAX_NODES, GraphPosterior, GraphPrior, SamplingSummary, accumulate_marginals,
    analytic_graph_diagnostics, edge_required, lagged_edge_required, lagged_link, log_prior_mask,
    n_directed_edges, normalize_log_weights,
};

/// Work budget of exact DBN enumeration: the most templates (labeled contemporaneous DAGs times
/// `2^lag_bits`) it keeps and scores.
///
/// Exact enumeration keeps every template, so its cost is the template count. The budget is the
/// largest count the earlier shape rule could reach (`p ≤ 4`, `max_lag ≤ 2`, at most ten lag
/// bits): 25 DAGs on three variables times `2^9` lag sets at lag 1. Larger spaces use template
/// MCMC.
pub(crate) const DBN_EXACT_MAX_TEMPLATES: u64 = 25 * (1 << 9);

/// Number of labeled DAGs on `n` nodes, `n = 0..=EXACT_ENUM_MAX_NODES`.
const LABELED_DAG_COUNTS: [u64; 7] = [1, 1, 3, 25, 543, 29_281, 3_781_503];

/// Whether the default exact listing of a `p`-variable template with `n_lag_bits` lag-edge
/// bits stays within [`DBN_EXACT_MAX_TEMPLATES`]. A lag space of 64 or more bits does not fit
/// that declaration. A caller who declares a wider listing quotes the product against the pool
/// instead, and holds the lag set as a mask.
fn exact_fits_budget(p: usize, n_lag_bits: usize) -> bool {
    if p > EXACT_ENUM_MAX_NODES || p >= LABELED_DAG_COUNTS.len() || n_lag_bits >= 64 {
        return false;
    }
    LABELED_DAG_COUNTS[p]
        .checked_mul(1u64 << n_lag_bits)
        .is_some_and(|templates| templates <= DBN_EXACT_MAX_TEMPLATES)
}

/// A template product the declaration or the word cannot hold. The operations stop is the receipt;
/// the sampler is not entered.
fn refuse_template_quote(ctx: &ExecutionContext) -> Result<GraphPosterior, DiscoveryError> {
    crate::exact_enumeration::admit_quote(ctx, 1, 1, u64::MAX, "exact DBN templates")?;
    Err(DiscoveryError::unsupported("exact DBN templates were not entered"))
}

/// Contemporaneous DAGs times `2^lag_bits`, without shifting a `u64`.
///
/// `None` when the shift or the product does not fit in `u128` (a lag space of 128 bits or more).
fn template_product(p: usize, n_lag_bits: usize) -> Option<u128> {
    let dags = if p < LABELED_DAG_COUNTS.len() {
        u128::from(LABELED_DAG_COUNTS[p])
    } else {
        u128::from(antecedent_core::graph_imputation_contract::labeled_dag_count(p))
    };
    let shift = u32::try_from(n_lag_bits).ok()?;
    let lags = 1u128.checked_shl(shift)?;
    dags.checked_mul(lags)
}

/// Bytes of one stored template times the template count. `None` when that product does not fit
/// in the memory word.
fn template_bytes(templates: u128) -> Option<u64> {
    u64::try_from(templates.checked_mul(32)?).ok()
}

/// Add one to the low `n_bits` of `mask`. Returns false when that addition overflows those bits.
///
/// This is the lag-space counter. It does not shift a `u64` by `n_bits`.
pub(crate) fn increment_lag_mask(mask: &mut LagMask, n_bits: usize) -> bool {
    for bit in 0..n_bits {
        let bit = crate::indexing::dense_u32(bit);
        if !mask.bit(bit) {
            mask.set_bit(bit, true);
            return true;
        }
        mask.set_bit(bit, false);
    }
    false
}

/// Bounded-lag DBN posterior over a stationary template.
///
/// Exact path: only while the template space (contemporaneous DAGs times `2^lag_bits`) is
/// within [`DBN_EXACT_MAX_TEMPLATES`]. Every other template uses MCMC, which handles a template
/// of any width (any number of variables and lags).
#[derive(Clone, Debug)]
pub struct DbnPosterior {
    /// Maximum template lag (zero selects a contemporaneous-only template).
    pub max_lag: u32,
    /// Force MCMC even when exact would fit.
    pub force_mcmc: bool,
    /// MCMC chains / warmup / draws when exact is unavailable.
    pub n_chains: u32,
    /// Warmup per chain.
    pub n_warmup: u32,
    /// Draws per chain.
    pub n_draws: u32,
    /// Declared exact-template count. `None` is [`DBN_EXACT_MAX_TEMPLATES`]: a larger product
    /// is sampled. `Some` asks for an exact listing of that many templates when the pool holds
    /// the byte quote.
    template_limit: Option<u64>,
}

/// What a DBN template is scored against: dimensions, lagged score data, prior and scoring
/// family.
#[derive(Clone, Copy)]
struct DbnTarget<'a> {
    p: usize,
    max_lag: u32,
    data: &'a GraphScoreData,
    prior: &'a GraphPrior,
    variables: &'a [VariableId],
    score_family: GraphScoreFamily,
    /// `(ln p, ln (1 - p))` of every ordered pair when the prior carries a per-edge map or soft
    /// tiers; it prices the lag edges `from_{t-lag} → to_t` of every lag alike. `None` keeps the
    /// global Bernoulli arithmetic.
    pair_logs: Option<&'a [(f64, f64)]>,
}

impl DbnTarget<'_> {
    fn score_cache(&self) -> LocalScoreCache {
        LocalScoreCache::new(crate::graph_score::graph_score_cache_key(
            self.score_family,
            self.data.n_vars,
            self.data.n_rows,
        ))
    }
}

impl Default for DbnPosterior {
    fn default() -> Self {
        Self::new(1)
    }
}

impl DbnPosterior {
    /// Construct with the maximum template lag, including zero for a static template.
    #[must_use]
    pub fn new(max_lag: u32) -> Self {
        Self {
            max_lag,
            force_mcmc: false,
            n_chains: 2,
            n_warmup: 200,
            n_draws: 400,
            template_limit: None,
        }
    }

    /// Force structure-style MCMC on the template.
    #[must_use]
    pub fn with_force_mcmc(mut self, force: bool) -> Self {
        self.force_mcmc = force;
        self
    }

    /// Ask for an exact listing of up to `templates` templates. The pool admits the byte quote
    /// of that product; a miss is a receipt and the sampler is not entered.
    #[must_use]
    pub fn with_template_limit(mut self, templates: u64) -> Self {
        self.template_limit = Some(templates);
        self
    }

    /// MCMC schedule for large templates.
    #[must_use]
    pub fn with_mcmc_schedule(mut self, n_chains: u32, n_warmup: u32, n_draws: u32) -> Self {
        self.n_chains = n_chains.max(2);
        self.n_warmup = n_warmup;
        self.n_draws = n_draws.max(4);
        self
    }

    /// Infer DBN template posterior from a time series.
    ///
    /// # Errors
    ///
    /// Short series, unsupported size, score, or empty support.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled DiscoverTemporal route, which runs this kernel function with the same inputs"
    )]
    pub fn run(
        &self,
        data: &TimeSeriesData,
        variables: &[VariableId],
        prior: &GraphPrior,
        score_family: GraphScoreFamily,
        ctx: &ExecutionContext,
    ) -> Result<GraphPosterior, DiscoveryError> {
        self.run_kernel(data, variables, prior, score_family, ctx)
    }

    #[doc(hidden)]
    pub fn run_kernel(
        &self,
        data: &TimeSeriesData,
        variables: &[VariableId],
        prior: &GraphPrior,
        score_family: GraphScoreFamily,
        ctx: &ExecutionContext,
    ) -> Result<GraphPosterior, DiscoveryError> {
        self.run_units(std::slice::from_ref(data), variables, prior, score_family, ctx)
    }

    /// Infer the DBN template posterior from the units of a panel: every unit's lag windows are
    /// built inside that unit and the rows are pooled into one score data set, so the template is
    /// the one structure the exchangeable units share and no unit boundary supplies a lagged
    /// parent.
    ///
    /// # Errors
    ///
    /// No usable rows, unsupported size, score, or empty support.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled DiscoverTemporal route, which runs this kernel function with the same inputs"
    )]
    pub fn run_panel(
        &self,
        units: &[TimeSeriesData],
        variables: &[VariableId],
        prior: &GraphPrior,
        score_family: GraphScoreFamily,
        ctx: &ExecutionContext,
    ) -> Result<GraphPosterior, DiscoveryError> {
        self.run_panel_kernel(units, variables, prior, score_family, ctx)
    }

    #[doc(hidden)]
    pub fn run_panel_kernel(
        &self,
        units: &[TimeSeriesData],
        variables: &[VariableId],
        prior: &GraphPrior,
        score_family: GraphScoreFamily,
        ctx: &ExecutionContext,
    ) -> Result<GraphPosterior, DiscoveryError> {
        self.run_units(units, variables, prior, score_family, ctx)
    }

    fn run_units(
        &self,
        units: &[TimeSeriesData],
        variables: &[VariableId],
        prior: &GraphPrior,
        score_family: GraphScoreFamily,
        ctx: &ExecutionContext,
    ) -> Result<GraphPosterior, DiscoveryError> {
        prior.validate_for(variables)?;
        prior.constraints.validate()?;
        if !matches!(score_family, GraphScoreFamily::GaussianBic) {
            return Err(DiscoveryError::unsupported(
                "DBN posterior currently supports GaussianBic only",
            ));
        }
        let p = variables.len();
        if p == 0 {
            return Err(DiscoveryError::unsupported(
                "DBN posterior requires at least one variable",
            ));
        }
        crate::graph_posterior::ensure_nodes_fit(
            p,
            "DBN posterior: the contemporaneous edge bits of this many variables are not \
             addressable by a u32 bit index",
        )?;
        let max_lag = self.max_lag;
        // The static GraphPrior constructors use (0, 0) as an unqualified prior.
        // In a DBN it covers the whole constructor template; any other range is explicit
        // and applies to contemporaneous as well as lagged edges.
        let temporal = &prior.constraints.temporal;
        let (min, max) = (temporal.min_lag.raw(), temporal.max_lag.raw());
        if min > max {
            return Err(DiscoveryError::unsupported("DBN prior min_lag exceeds max_lag"));
        }
        let (min, max) = if (min, max) == (0, 0) { (0, max_lag) } else { (min, max) };
        let mut knowledge = prior.constraints.clone();
        knowledge.temporal.min_lag = Lag::from_raw(min);
        knowledge.temporal.max_lag = Lag::from_raw(max.min(max_lag));
        knowledge
            .check_background_knowledge(crate::constraints::KnowledgeScope::Lagged, variables)
            .map_err(DiscoveryError::Knowledge)?;
        if prior
            .constraints
            .required
            .iter()
            .any(|link| link.source_lag.is_contemporaneous() && link.source == link.target)
        {
            return Err(DiscoveryError::unsupported(
                "DBN cannot require a contemporaneous self edge",
            ));
        }
        let n_lag_bits = (max_lag as usize).saturating_mul(p.saturating_mul(p));
        if u32::try_from(n_lag_bits).is_err() {
            return Err(DiscoveryError::unsupported(
                "DBN posterior: the lag-edge bits of this template are not addressable by a u32 \
                 bit index",
            ));
        }

        let (score_data, _) = build_lagged_score_data(units, variables, max_lag)?;

        let pair_logs = (prior.edge_priors.is_some() || prior.soft_tiers.is_some()).then(|| {
            crate::edge_prior::pair_logs(
                p,
                variables,
                prior.edge_inclusion,
                prior.edge_priors.as_ref(),
                prior.soft_tiers.as_ref(),
            )
        });
        let target = DbnTarget {
            p,
            max_lag,
            data: &score_data,
            prior,
            variables,
            score_family,
            pair_logs: pair_logs.as_deref(),
        };
        if self.force_mcmc {
            return self.run_mcmc(&target, ctx);
        }
        if let Some(limit) = self.template_limit {
            if template_product(p, n_lag_bits).is_none_or(|templates| templates > u128::from(limit))
            {
                return refuse_template_quote(ctx);
            }
        } else if !exact_fits_budget(p, n_lag_bits) {
            return self.run_mcmc(&target, ctx);
        }
        Self::run_exact(&target, ctx)
    }

    fn run_exact(
        target: &DbnTarget<'_>,
        ctx: &ExecutionContext,
    ) -> Result<GraphPosterior, DiscoveryError> {
        let DbnTarget { p, max_lag, prior, variables, .. } = *target;
        if p > 8 {
            // The listing's node set is a byte, the same width as the DAG enumerator.
            crate::exact_enumeration::admit_quote(
                ctx,
                8,
                1,
                u64::try_from(p).unwrap_or(u64::MAX),
                "exact DBN templates",
            )?;
            return Err(DiscoveryError::unsupported("exact DBN templates were not entered"));
        }
        let n_lag_bits = (max_lag as usize) * p * p;
        let est_bytes =
            template_product(p, n_lag_bits).and_then(template_bytes).unwrap_or(u64::MAX);
        crate::exact_enumeration::admit_quote(
            ctx,
            usize::MAX,
            est_bytes,
            0,
            "exact DBN templates",
        )?;
        let contemp = enumerate_unique_dags(p);
        let mut kept_masks = Vec::new();
        let mut kept_lag = Vec::new();
        let mut kept_log = Vec::new();
        let mut rejected = 0u64;
        let mut cache = target.score_cache();
        let mut seen = 0u64;

        // Per mask: `Some(terms)` scores from the target tables, `Some(None)` refuses every
        // template on it, `None` scores each template in full.
        let mut record = |cmask: &AdjacencyMask,
                          lmask: LagMask,
                          terms: Option<&Option<TemplateTerms>>,
                          cache: &mut LocalScoreCache| {
            let scored = match terms {
                Some(Some(terms)) => terms.score(&lmask, target),
                Some(None) => None,
                None => score_dbn_template(cmask, &lmask, target, cache),
            };
            match scored {
                Some(lw) => {
                    kept_masks.push(cmask.clone());
                    kept_lag.push(lmask);
                    kept_log.push(lw);
                    false
                }
                None => true,
            }
        };

        for cmask in &contemp {
            if log_prior_mask(cmask, p, prior, variables).is_none() {
                rejected += 1;
                continue;
            }
            let terms = TemplateTerms::build(cmask, target, &mut cache);
            if n_lag_bits >= 64 {
                // A lag set wider than one word is the mask itself. Counting it with a shift
                // would overflow; the bit odometer is the same order as `0..2^bits`.
                let mut lmask = LagMask::EMPTY;
                loop {
                    if seen.is_multiple_of(4096) && ctx.cancellation.is_cancelled() {
                        return Err(DiscoveryError::Cancelled);
                    }
                    let current = lmask.clone();
                    if record(cmask, current, terms.as_ref(), &mut cache) {
                        rejected += 1;
                    }
                    seen += 1;
                    if !increment_lag_mask(&mut lmask, n_lag_bits) {
                        break;
                    }
                }
            } else {
                let lag_limit = 1u64 << n_lag_bits;
                for lword in 0..lag_limit {
                    if lword % 4096 == 0 && ctx.cancellation.is_cancelled() {
                        return Err(DiscoveryError::Cancelled);
                    }
                    if record(cmask, LagMask::from_word(lword), terms.as_ref(), &mut cache) {
                        rejected += 1;
                    }
                }
            }
        }
        if kept_masks.is_empty() {
            return Err(DiscoveryError::unsupported("no valid DBN templates under prior"));
        }
        let weights = normalize_log_weights(&kept_log)?;
        let ess = kish_ess(&weights);
        let (edge, orient) = accumulate_marginals(p, &weights, &kept_masks);
        let lagged = accumulate_lagged_marginals(p, max_lag, &weights, &kept_lag);
        let diagnostics = analytic_graph_diagnostics(kept_masks.len(), ess);
        GraphPosterior::from_atoms(
            p,
            weights,
            kept_masks,
            edge,
            orient,
            SamplingSummary { ess, diagnostics, rejected_invalid: rejected },
        )?
        .with_lagged_marginals(max_lag, lagged)?
        .with_lag_masks(kept_lag)
    }

    #[allow(
        clippy::neg_cmp_op_on_partial_ord,
        reason = "negated comparison is deliberate: a NaN input must take the rejecting branch, which the un-negated form would let through"
    )]
    #[allow(
        clippy::too_many_lines,
        reason = "one linear pass whose steps share local state; splitting it would thread the same locals through helpers"
    )]
    fn run_mcmc(
        &self,
        target: &DbnTarget<'_>,
        ctx: &ExecutionContext,
    ) -> Result<GraphPosterior, DiscoveryError> {
        use crate::graph_mcmc::{
            GraphMcmcSchedule, diagnostics_from_traces, run_parallel_mask_chains,
        };
        use std::collections::HashMap;

        let DbnTarget { p, max_lag, .. } = *target;

        let schedule = GraphMcmcSchedule {
            n_chains: self.n_chains,
            n_warmup: self.n_warmup,
            n_draws: self.n_draws,
            thin: 1,
        };
        let (n_chains, n_warmup, n_draws, _) = schedule.as_usize();
        let n_lag_bits = (max_lag as usize) * p * p;
        let n_params = n_directed_edges(p) + n_lag_bits;

        // Start inside the constrained support: every required contemporaneous and lagged
        // edge present. From the empty template a run with two or more required edges could
        // never take a single-bit step into support, and with one it would record the
        // invalid empty template as a posterior sample until the right bit was proposed.
        let (init_cmask, init_lmask, init_score) = initial_dbn_state(target)?;

        let (samples, rejected, scores, chains_moved) =
            run_parallel_mask_chains(ctx, n_chains, n_draws, n_params, |chain, inner| {
                let mut rng = inner.rng.stream_for(StreamDomain::McmcDbn, chain as u64);
                let mut walker = DbnWalker {
                    target,
                    cache: target.score_cache(),
                    p,
                    max_lag,
                    cmask: init_cmask.clone(),
                    lmask: init_lmask.clone(),
                    cur: init_score,
                    pending_c: init_cmask.clone(),
                    pending_l: init_lmask.clone(),
                };
                // `thin` is 1: the historical loop kept every post-warmup step.
                let run = run_mask_chain(
                    &MaskChainPlan { chain_index: chain, n_warmup, n_draws, thin: 1, n_params },
                    inner,
                    &mut rng,
                    &mut walker,
                )?;
                Ok(run)
            })?;

        let directed = n_directed_edges(p);
        let indicator = |chain: usize, draw: usize, parameter: usize| {
            let (current, lagged) = &samples[chain][draw];
            if parameter < directed {
                current.bit(crate::indexing::dense_u32(parameter))
            } else {
                lagged.bit(crate::indexing::dense_u32(parameter - directed))
            }
        };
        let (diagnostics, summary) = diagnostics_from_traces(
            &schedule,
            &indicator,
            &scores,
            n_params,
            chains_moved,
            true,
            "DBN MCMC diagnostics gate refused posterior",
        )?;
        let param_mcse = summary.mcse;
        // Trace parameters: contemporaneous edges (i != j, row-major), then lag bits.
        let mut edge_mcse = vec![0.0; p * p];
        let mut idx = 0;
        for i in 0..p {
            for j in 0..p {
                if i != j {
                    edge_mcse[i * p + j] = param_mcse[idx];
                    idx += 1;
                }
            }
        }
        let lagged_mcse = param_mcse[idx..].to_vec();

        let mut counts: HashMap<(AdjacencyMask, LagMask), u64> = HashMap::new();
        for chain in &samples {
            for key in chain {
                *counts.entry(key.clone()).or_insert(0) += 1;
            }
        }
        let total: f64 = counts.values().map(|&c| c as f64).sum();
        if !(total > 0.0) {
            return Err(DiscoveryError::unsupported("DBN MCMC produced no samples"));
        }
        let mut masks = Vec::new();
        let mut lags = Vec::new();
        let mut weights = Vec::new();
        let mut ordered: Vec<_> = counts.into_iter().collect();
        ordered.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        for ((cm, lm), c) in ordered {
            masks.push(cm);
            lags.push(lm);
            weights.push(c as f64 / total);
        }
        let ess = kish_ess(&weights);
        let (edge, orient) = accumulate_marginals(p, &weights, &masks);
        let lagged = accumulate_lagged_marginals(p, max_lag, &weights, &lags);
        GraphPosterior::from_atoms(
            p,
            weights,
            masks,
            edge,
            orient,
            SamplingSummary { ess, diagnostics, rejected_invalid: rejected },
        )?
        .with_lagged_marginals(max_lag, lagged)?
        .with_lag_masks(lags)?
        .with_edge_mcse(edge_mcse)?
        .with_lagged_edge_mcse(lagged_mcse)
    }
}

/// Template with every required contemporaneous and lagged edge present, and its score.
///
/// # Errors
///
/// The required-edge template is cyclic, violates a constraint, or has no finite score.
fn initial_dbn_state(
    target: &DbnTarget<'_>,
) -> Result<(AdjacencyMask, LagMask, f64), DiscoveryError> {
    let DbnTarget { p, max_lag, prior, variables, .. } = *target;
    let mut cmask = AdjacencyMask::EMPTY;
    let mut lmask = LagMask::EMPTY;
    for i in 0..p {
        for j in 0..p {
            if i != j && edge_required(&prior.constraints, variables, i, j) {
                cmask.set_edge(p, i, j, true);
            }
            for lag in 1..=max_lag {
                if lagged_edge_required(&prior.constraints, variables, i, lag, j) {
                    lmask.set_bit(lag_bit(p, max_lag, lag, i, j), true);
                }
            }
        }
    }
    let mut cache = target.score_cache();
    let score = score_dbn_template(&cmask, &lmask, target, &mut cache)
        .filter(|s| s.is_finite())
        .ok_or_else(|| {
            DiscoveryError::unsupported(
                "required-edge template is cyclic, violates constraints, or has no finite score",
            )
        })?;
    Ok((cmask, lmask, score))
}

/// Lagged score rows of every unit, stacked: each unit's `(x_t, x_{t-1}, ..., x_{t-L})` rows are
/// built inside that unit, so a row never takes a lagged value from another unit.
fn build_lagged_score_data(
    units: &[TimeSeriesData],
    variables: &[VariableId],
    max_lag: u32,
) -> Result<(GraphScoreData, usize), DiscoveryError> {
    let p = variables.len();
    let l = max_lag as usize;
    let n_cols = p * (l + 1);
    let n_rows: usize = units.iter().map(|unit| unit.row_count().saturating_sub(l)).sum();
    if n_rows < 2 {
        return Err(DiscoveryError::stats_msg("insufficient time points for DBN lag window"));
    }
    let mut flat = vec![0.0; n_cols * n_rows];
    let mut offset = 0;
    for data in units {
        let t_len = data.row_count();
        let unit_rows = t_len.saturating_sub(l);
        for (vi, &vid) in variables.iter().enumerate() {
            let series = data.float64_values(vid).map_err(DiscoveryError::from)?;
            if series.len() != t_len {
                return Err(DiscoveryError::data_msg("series length mismatch"));
            }
            for lag in 0..=l {
                let col = lag * p + vi;
                for r in 0..unit_rows {
                    let t = r + l;
                    flat[col * n_rows + offset + r] = series[t - lag];
                }
            }
        }
        offset += unit_rows;
    }
    Ok((GraphScoreData::new(n_rows, n_cols, Arc::from(flat))?, n_rows))
}

fn lag_bit(p: usize, max_lag: u32, lag: u32, from: usize, to: usize) -> u32 {
    debug_assert!(lag >= 1 && lag <= max_lag);
    let block = (lag as usize - 1) * p * p;
    crate::indexing::dense_u32(block + from * p + to)
}

fn has_lag_edge(lmask: &LagMask, p: usize, max_lag: u32, lag: u32, from: usize, to: usize) -> bool {
    lmask.bit(lag_bit(p, max_lag, lag, from, to))
}

fn validate_dbn_lag_mask(
    mask: &LagMask,
    n_vars: usize,
    max_lag: u32,
    converter: &str,
) -> Result<(), DiscoveryError> {
    let bits = if max_lag == 0 {
        Some(0)
    } else {
        n_vars.checked_mul(n_vars).and_then(|block| block.checked_mul(max_lag as usize))
    };
    let bits = bits
        .filter(|&count| count.checked_sub(1).is_none_or(|last| u32::try_from(last).is_ok()))
        .ok_or_else(|| {
            DiscoveryError::data_msg(format!(
                "{converter}: lagged edge bits of the template exceed u32 index space"
            ))
        })?;
    // Heap masks have no trailing zero words and inline masks have just four words.
    // Looking for the highest set bit therefore takes bounded work without visiting edges.
    let words = mask.words();
    if let Some(word) = words.iter().rposition(|&value| value != 0) {
        let bit = word.saturating_mul(64).saturating_add(63 - words[word].leading_zeros() as usize);
        if bit >= bits {
            return Err(DiscoveryError::data_msg(format!(
                "{converter}: lagged mask sets bit {bit} outside the {bits}-bit template"
            )));
        }
    }
    Ok(())
}

/// Build a [`TemporalDag`](antecedent_graph::TemporalDag) from contemporaneous + lag masks (DBN template atom).
///
/// Contemporaneous edges use lag 0 → lag 0; lag-`ℓ` edges use source lag `ℓ`
/// into contemporaneous targets.
///
/// # Errors
///
/// Invalid contemporaneous DAG, a lag mask outside the template, or graph mutation failures.
pub fn temporal_dag_from_dbn_atoms(
    cmask: impl Into<AdjacencyMask>,
    lmask: impl Into<LagMask>,
    n_vars: usize,
    max_lag: u32,
    variables: &[VariableId],
) -> Result<antecedent_graph::TemporalDag, DiscoveryError> {
    temporal_dag_from_dbn_atoms_cancellable(cmask, lmask, n_vars, max_lag, variables, || false)
        .map(|graph| graph.expect("cancellation disabled"))
}

/// The same conversion, polling cancellation at bounded row boundaries.
pub fn temporal_dag_from_dbn_atoms_cancellable(
    cmask: impl Into<AdjacencyMask>,
    lmask: impl Into<LagMask>,
    n_vars: usize,
    max_lag: u32,
    variables: &[VariableId],
    mut cancelled: impl FnMut() -> bool,
) -> Result<Option<antecedent_graph::TemporalDag>, DiscoveryError> {
    use antecedent_core::Lag;
    use antecedent_graph::TemporalDag;
    use antecedent_graph::unfold::ensure_lagged;

    if cancelled() {
        return Ok(None);
    }
    let (cmask, lmask) = (cmask.into(), lmask.into());

    if variables.len() != n_vars {
        return Err(DiscoveryError::data_msg(
            "temporal_dag_from_dbn_atoms: variables length != n_vars",
        ));
    }
    if !mask_is_dag(&cmask, n_vars) {
        let refusal = antecedent_graph::error::CyclicDagRefusal::condensation(
            antecedent_graph::error::DagOperation::Discovery,
        );
        return Err(DiscoveryError::data_msg(format!(
            "temporal_dag_from_dbn_atoms: contemporaneous mask is not a DAG; {refusal}"
        )));
    }
    if cancelled() {
        return Ok(None);
    }
    validate_dbn_lag_mask(&lmask, n_vars, max_lag, "temporal_dag_from_dbn_atoms")?;
    let mut g = TemporalDag::empty();
    if n_vars == 0 {
        return Ok(Some(g));
    }
    // Contemporaneous edges.
    for i in 0..n_vars {
        if cancelled() {
            return Ok(None);
        }
        for j in 0..n_vars {
            if i != j && cmask.has_edge(n_vars, i, j) {
                let from = ensure_lagged(&mut g, variables[i], Lag::CONTEMPORANEOUS)?;
                let to = ensure_lagged(&mut g, variables[j], Lag::CONTEMPORANEOUS)?;
                g.insert_directed(from, to)?;
            }
        }
    }
    // Lagged edges: X_{t-lag} → Y_t.
    for lag in 1..=max_lag {
        if cancelled() {
            return Ok(None);
        }
        for i in 0..n_vars {
            if cancelled() {
                return Ok(None);
            }
            for j in 0..n_vars {
                if has_lag_edge(&lmask, n_vars, max_lag, lag, i, j) {
                    let from = ensure_lagged(&mut g, variables[i], Lag::from_raw(lag))?;
                    let to = ensure_lagged(&mut g, variables[j], Lag::CONTEMPORANEOUS)?;
                    g.insert_directed(from, to)?;
                }
            }
        }
    }
    if cancelled() {
        return Ok(None);
    }
    Ok(Some(g))
}

/// Shared surface over the temporal graph types that accept lagged nodes, so
/// [`ensure_lagged`] can be written once.
trait LaggedGraph {
    fn nodes(&self) -> &[NodeRef];
    fn add_lagged(&mut self, variable: VariableId, lag: Lag) -> Result<DenseNodeId, GraphError>;
}

impl LaggedGraph for TemporalCpdag {
    fn nodes(&self) -> &[NodeRef] {
        TemporalCpdag::nodes(self)
    }
    fn add_lagged(&mut self, variable: VariableId, lag: Lag) -> Result<DenseNodeId, GraphError> {
        TemporalCpdag::add_lagged(self, variable, lag)
    }
}

impl LaggedGraph for TemporalPag {
    fn nodes(&self) -> &[NodeRef] {
        TemporalPag::nodes(self)
    }
    fn add_lagged(&mut self, variable: VariableId, lag: Lag) -> Result<DenseNodeId, GraphError> {
        TemporalPag::add_lagged(self, variable, lag)
    }
}

fn ensure_lagged<G: LaggedGraph>(
    graph: &mut G,
    variable: VariableId,
    lag: Lag,
) -> Result<DenseNodeId, DiscoveryError> {
    for (i, node) in graph.nodes().iter().enumerate() {
        if let NodeRef::Lagged { variable: existing, lag: existing_lag } = node
            && *existing == variable
            && *existing_lag == lag
        {
            return Ok(DenseNodeId::try_from_usize(i)?);
        }
    }
    Ok(graph.add_lagged(variable, lag)?)
}

/// Build a [`TemporalCpdag`] from contemporaneous + lag masks.
///
/// Contemporaneous packing matches [`crate::adjacency_mask::cpdag_from_adjacency_mask`]: both
/// directed bits encode an undirected edge. Lag-`ℓ` bits are time-oriented
/// `X_{t-ℓ} → Y_t` edges.
///
/// # Errors
///
/// Variable-count mismatch, a lag mask outside the template, or a graph mutation the
/// `TemporalCpdag` rejects.
pub fn temporal_cpdag_from_dbn_atoms(
    cmask: impl Into<AdjacencyMask>,
    lmask: impl Into<LagMask>,
    n_vars: usize,
    max_lag: u32,
    variables: &[VariableId],
) -> Result<TemporalCpdag, DiscoveryError> {
    temporal_cpdag_from_dbn_atoms_cancellable(cmask, lmask, n_vars, max_lag, variables, || false)
        .map(|graph| graph.expect("cancellation disabled"))
}

/// Convert a temporal CPDAG while polling at each input row.
pub fn temporal_cpdag_from_dbn_atoms_cancellable(
    cmask: impl Into<AdjacencyMask>,
    lmask: impl Into<LagMask>,
    n_vars: usize,
    max_lag: u32,
    variables: &[VariableId],
    mut cancelled: impl FnMut() -> bool,
) -> Result<Option<TemporalCpdag>, DiscoveryError> {
    if cancelled() {
        return Ok(None);
    }
    let (cmask, lmask) = (cmask.into(), lmask.into());
    if variables.len() != n_vars {
        return Err(DiscoveryError::data_msg(
            "temporal_cpdag_from_dbn_atoms: variables length != n_vars",
        ));
    }
    validate_dbn_lag_mask(&lmask, n_vars, max_lag, "temporal_cpdag_from_dbn_atoms")?;
    let mut graph = TemporalCpdag::empty();
    if n_vars == 0 {
        return Ok(Some(graph));
    }
    for i in 0..n_vars {
        if cancelled() {
            return Ok(None);
        }
        for j in (i + 1)..n_vars {
            let ij = cmask.has_edge(n_vars, i, j);
            let ji = cmask.has_edge(n_vars, j, i);
            if !ij && !ji {
                continue;
            }
            let a = ensure_lagged(&mut graph, variables[i], Lag::CONTEMPORANEOUS)?;
            let b = ensure_lagged(&mut graph, variables[j], Lag::CONTEMPORANEOUS)?;
            if ij && ji {
                graph.insert_undirected(a, b)?;
            } else if ij {
                graph.insert_directed(a, b)?;
            } else {
                graph.insert_directed(b, a)?;
            }
        }
    }
    for lag in 1..=max_lag {
        if cancelled() {
            return Ok(None);
        }
        for i in 0..n_vars {
            if cancelled() {
                return Ok(None);
            }
            for j in 0..n_vars {
                if has_lag_edge(&lmask, n_vars, max_lag, lag, i, j) {
                    let from = ensure_lagged(&mut graph, variables[i], Lag::from_raw(lag))?;
                    let to = ensure_lagged(&mut graph, variables[j], Lag::CONTEMPORANEOUS)?;
                    graph.insert_directed(from, to)?;
                }
            }
        }
    }
    if cancelled() {
        return Ok(None);
    }
    Ok(Some(graph))
}

/// Build a [`TemporalPag`] from contemporaneous + lag + circle-mark masks.
///
/// Contemporaneous packing matches [`crate::adjacency_mask::pag_from_adjacency_mask`]. Lag-`ℓ`
/// bits are time-oriented directed edges.
///
/// # Errors
///
/// Variable-count mismatch, a lag mask outside the template, or a graph mutation the
/// `TemporalPag` rejects.
pub fn temporal_pag_from_dbn_atoms(
    cmask: impl Into<AdjacencyMask>,
    lmask: impl Into<LagMask>,
    mark_mask: impl Into<AdjacencyMask>,
    n_vars: usize,
    max_lag: u32,
    variables: &[VariableId],
) -> Result<TemporalPag, DiscoveryError> {
    temporal_pag_from_dbn_atoms_cancellable(
        cmask,
        lmask,
        mark_mask,
        n_vars,
        max_lag,
        variables,
        || false,
    )
    .map(|graph| graph.expect("cancellation disabled"))
}

/// Convert a temporal PAG while polling at each input row.
pub fn temporal_pag_from_dbn_atoms_cancellable(
    cmask: impl Into<AdjacencyMask>,
    lmask: impl Into<LagMask>,
    mark_mask: impl Into<AdjacencyMask>,
    n_vars: usize,
    max_lag: u32,
    variables: &[VariableId],
    mut cancelled: impl FnMut() -> bool,
) -> Result<Option<TemporalPag>, DiscoveryError> {
    if cancelled() {
        return Ok(None);
    }
    let (cmask, lmask, mark_mask) = (cmask.into(), lmask.into(), mark_mask.into());
    if variables.len() != n_vars {
        return Err(DiscoveryError::data_msg(
            "temporal_pag_from_dbn_atoms: variables length != n_vars",
        ));
    }
    validate_dbn_lag_mask(&lmask, n_vars, max_lag, "temporal_pag_from_dbn_atoms")?;
    let mut graph = TemporalPag::empty();
    if n_vars == 0 {
        return Ok(Some(graph));
    }
    for i in 0..n_vars {
        if cancelled() {
            return Ok(None);
        }
        for j in (i + 1)..n_vars {
            let ij = cmask.has_edge(n_vars, i, j);
            let ji = cmask.has_edge(n_vars, j, i);
            if !ij && !ji {
                continue;
            }
            let a = ensure_lagged(&mut graph, variables[i], Lag::CONTEMPORANEOUS)?;
            let b = ensure_lagged(&mut graph, variables[j], Lag::CONTEMPORANEOUS)?;
            let circle_a = mark_mask.has_edge(n_vars, i, j);
            let circle_b = mark_mask.has_edge(n_vars, j, i);
            if ij && ji {
                if circle_a && circle_b {
                    graph.insert_circle_circle_with_middle(a, b, MiddleMark::Empty)?;
                } else if !circle_a && !circle_b {
                    graph.insert_marked(MarkedEdge::bidirected(a, b))?;
                } else if circle_a {
                    graph.insert_circle_arrow(a, b)?;
                } else {
                    graph.insert_circle_arrow(b, a)?;
                }
            } else if ij {
                if circle_a {
                    graph.insert_circle_arrow(a, b)?;
                } else {
                    graph.insert_directed(a, b)?;
                }
            } else if circle_b {
                graph.insert_circle_arrow(b, a)?;
            } else {
                graph.insert_directed(b, a)?;
            }
        }
    }
    for lag in 1..=max_lag {
        if cancelled() {
            return Ok(None);
        }
        for i in 0..n_vars {
            if cancelled() {
                return Ok(None);
            }
            for j in 0..n_vars {
                if has_lag_edge(&lmask, n_vars, max_lag, lag, i, j) {
                    let from = ensure_lagged(&mut graph, variables[i], Lag::from_raw(lag))?;
                    let to = ensure_lagged(&mut graph, variables[j], Lag::CONTEMPORANEOUS)?;
                    graph.insert_directed(from, to)?;
                }
            }
        }
    }
    if cancelled() {
        return Ok(None);
    }
    Ok(Some(graph))
}

/// Build a [`TemporalDag`](antecedent_graph::TemporalDag) from a single-word contemporaneous
/// mask and a lag mask: [`temporal_dag_from_dbn_atoms`] for a graph on at most eight nodes.
///
/// # Errors
///
/// Invalid contemporaneous DAG or graph mutation failures.
pub fn temporal_dag_from_dbn_masks(
    cmask: u64,
    lmask: u64,
    n_vars: usize,
    max_lag: u32,
    variables: &[VariableId],
) -> Result<antecedent_graph::TemporalDag, DiscoveryError> {
    temporal_dag_from_dbn_atoms(cmask, lmask, n_vars, max_lag, variables)
}

/// Build a [`TemporalCpdag`] from a single-word contemporaneous mask and a lag mask:
/// [`temporal_cpdag_from_dbn_atoms`] for a graph on at most eight nodes.
///
/// # Errors
///
/// Variable-count mismatch or a graph mutation the `TemporalCpdag` rejects.
pub fn temporal_cpdag_from_dbn_masks(
    cmask: u64,
    lmask: u64,
    n_vars: usize,
    max_lag: u32,
    variables: &[VariableId],
) -> Result<TemporalCpdag, DiscoveryError> {
    temporal_cpdag_from_dbn_atoms(cmask, lmask, n_vars, max_lag, variables)
}

/// Build a [`TemporalPag`] from single-word contemporaneous, lag and circle-mark masks:
/// [`temporal_pag_from_dbn_atoms`] for a graph on at most eight nodes.
///
/// # Errors
///
/// Variable-count mismatch or a graph mutation the `TemporalPag` rejects.
pub fn temporal_pag_from_dbn_masks(
    cmask: u64,
    lmask: u64,
    mark_mask: u64,
    n_vars: usize,
    max_lag: u32,
    variables: &[VariableId],
) -> Result<TemporalPag, DiscoveryError> {
    temporal_pag_from_dbn_atoms(cmask, lmask, mark_mask, n_vars, max_lag, variables)
}

fn score_dbn_template(
    cmask: &AdjacencyMask,
    lmask: &LagMask,
    target: &DbnTarget<'_>,
    cache: &mut LocalScoreCache,
) -> Option<f64> {
    let p = target.p;
    let lp = template_log_prior(cmask, target)?;
    let index = crate::constraints::ConstraintIndex::compile(&target.prior.constraints);
    let mut total = lp;
    for j in 0..p {
        let present = |lag: u32, i: usize| has_lag_edge(lmask, p, target.max_lag, lag, i, j);
        total += target_score(j, cmask, present, target, &index, cache)?;
    }
    Some(lag_prior_tail(total, lmask, target))
}

/// The contemporaneous part of a template's score: `None` when the mask is no DAG, carries an
/// edge under a positive minimum lag, or has no prior mass.
fn template_log_prior(cmask: &AdjacencyMask, target: &DbnTarget<'_>) -> Option<f64> {
    let DbnTarget { p, max_lag, prior, variables, .. } = *target;
    if !mask_is_dag(cmask, p) {
        return None;
    }
    let temporal = &prior.constraints.temporal;
    let (min, max) = (temporal.min_lag.raw(), temporal.max_lag.raw());
    let (min, _) = if (min, max) == (0, 0) { (0, max_lag) } else { (min, max) };
    if min > 0 && cmask.count_ones() != 0 {
        return None;
    }
    log_prior_mask(cmask, p, prior, variables)
}

/// The local score of target `j` with its contemporaneous parents from `cmask` and the lag
/// parents `present(lag, i)`, or `None` when a lag edge falls outside the lag range, is
/// forbidden, leaves a required one out, exceeds the parent cap, or has no finite score.
fn target_score(
    j: usize,
    cmask: &AdjacencyMask,
    present: impl Fn(u32, usize) -> bool,
    target: &DbnTarget<'_>,
    index: &crate::constraints::ConstraintIndex,
    cache: &mut LocalScoreCache,
) -> Option<f64> {
    let DbnTarget { p, max_lag, data, prior, variables, .. } = *target;
    let temporal = &prior.constraints.temporal;
    let (min, max) = (temporal.min_lag.raw(), temporal.max_lag.raw());
    let (min, max) = if (min, max) == (0, 0) { (0, max_lag) } else { (min, max) };
    // Lag edges: apply max-parents including lagged.
    let max_pa = prior.constraints.max_parents.unwrap_or(usize::MAX);
    let mut pa: Vec<u32> = parents_of(cmask, p, j);
    for lag in 1..=max_lag {
        for i in 0..p {
            let present = present(lag, i);
            // `log_prior_mask` enforces forbidden/required on the contemporaneous mask only —
            // `edge_forbidden`/`edge_required` build their `LaggedLink` with both endpoints
            // pinned to `Lag::CONTEMPORANEOUS`, so they structurally cannot see a lag > 0
            // constraint. Without this, a forbidden `X_{t-1} → Y_t` was a complete no-op for
            // this engine and could carry posterior mass.
            if present && (lag < min || lag > max) {
                return None;
            }
            if present && index.is_forbidden(&prior.constraints, lagged_link(variables, i, lag, j))
            {
                return None;
            }
            if !present && lagged_edge_required(&prior.constraints, variables, i, lag, j) {
                return None;
            }
            if present {
                // Column index for (i, lag) in lagged design.
                pa.push(crate::indexing::dense_u32(lag as usize * p + i));
            }
        }
    }
    if pa.len() > max_pa {
        return None;
    }
    pa.sort_unstable();
    pa.dedup();
    let s = cache.local_score(data, crate::indexing::dense_u32(j), &Arc::from(pa)).ok()?;
    s.is_finite().then_some(s)
}

/// Add the prior of the lag edges to `total`, in the fixed order of the template score.
fn lag_prior_tail(mut total: f64, lmask: &LagMask, target: &DbnTarget<'_>) -> f64 {
    let DbnTarget { p, max_lag, prior, pair_logs, .. } = *target;
    // Per-edge prior on lag edges: each (from, to) pair is priced alike at every lag.
    if let Some(pairs) = pair_logs {
        for lag in 1..=max_lag {
            for from in 0..p {
                for to in 0..p {
                    let (present, absent) = pairs[from * p + to];
                    total += if has_lag_edge(lmask, p, max_lag, lag, from, to) {
                        present
                    } else {
                        absent
                    };
                }
            }
        }
    } else if let Some(pr) = prior.edge_inclusion {
        // Weak Bernoulli prior on lag edges when edge_inclusion set.
        let lp_e = pr.ln();
        let lq = (1.0 - pr).ln();
        let n_lag_bits = (max_lag as usize) * p * p;
        for b in 0..n_lag_bits {
            total += if lmask.bit(crate::indexing::dense_u32(b)) { lp_e } else { lq };
        }
    }
    total
}

/// Every target's score under every set of its lag parents, for one contemporaneous mask.
///
/// A template's score is the contemporaneous prior, plus each target's local score in node
/// order, plus the lag-edge prior. A target's term depends on the mask and on that target's lag
/// parents alone. So the exact listing scores each `(target, lag-parent set)` once per mask
/// (`p · 2^(max_lag · p)` local scores) instead of once per template
/// (`p · 2^(max_lag · p²)`). It then adds the same terms in the same order, bit for bit.
struct TemplateTerms {
    log_prior: f64,
    /// `scores[j][set]`, where bit `(lag - 1) · p + i` of `set` is the lag edge `i_{t-lag} → j_t`.
    scores: Vec<Vec<Option<f64>>>,
}

impl TemplateTerms {
    /// The terms of `cmask`, or `None` when every template on it is refused. `None` too when a
    /// target's lag-parent sets do not fit one machine word, which the template listing could
    /// not reach anyway.
    #[allow(
        clippy::option_option,
        reason = "The outer option selects table scoring and the inner option admits the mask."
    )]
    fn build(
        cmask: &AdjacencyMask,
        target: &DbnTarget<'_>,
        cache: &mut LocalScoreCache,
    ) -> Option<Option<Self>> {
        let DbnTarget { p, max_lag, .. } = *target;
        let width = (max_lag as usize).checked_mul(p)?;
        if width >= 32 {
            return None;
        }
        let Some(log_prior) = template_log_prior(cmask, target) else {
            return Some(None);
        };
        let index = crate::constraints::ConstraintIndex::compile(&target.prior.constraints);
        let scores = (0..p)
            .map(|j| {
                (0..1usize << width)
                    .map(|set| {
                        let present =
                            |lag: u32, i: usize| (set >> ((lag as usize - 1) * p + i)) & 1 == 1;
                        target_score(j, cmask, present, target, &index, cache)
                    })
                    .collect()
            })
            .collect();
        Some(Some(Self { log_prior, scores }))
    }

    /// The score of the template `(cmask, lmask)`: [`score_dbn_template`] bit for bit.
    fn score(&self, lmask: &LagMask, target: &DbnTarget<'_>) -> Option<f64> {
        let DbnTarget { p, max_lag, .. } = *target;
        let mut total = self.log_prior;
        for (j, row) in self.scores.iter().enumerate() {
            let mut set = 0usize;
            for lag in 1..=max_lag {
                for i in 0..p {
                    if has_lag_edge(lmask, p, max_lag, lag, i, j) {
                        set |= 1 << ((lag as usize - 1) * p + i);
                    }
                }
            }
            total += row[set]?;
        }
        Some(lag_prior_tail(total, lmask, target))
    }
}

fn accumulate_lagged_marginals(
    p: usize,
    max_lag: u32,
    weights: &[f64],
    lag_masks: &[LagMask],
) -> Vec<f64> {
    let cell = (max_lag as usize) * p * p;
    let mut out = vec![0.0; cell];
    for (&w, lm) in weights.iter().zip(lag_masks.iter()) {
        for b in lm.set_bits() {
            if let Some(slot) = out.get_mut(b as usize) {
                *slot += w;
            }
        }
    }
    out
}

struct DbnWalker<'a> {
    target: &'a DbnTarget<'a>,
    cache: LocalScoreCache,
    p: usize,
    max_lag: u32,
    cmask: AdjacencyMask,
    lmask: LagMask,
    cur: f64,
    pending_c: AdjacencyMask,
    pending_l: LagMask,
}

impl MaskChain for DbnWalker<'_> {
    type Sample = (AdjacencyMask, LagMask);

    fn current_score(&self) -> f64 {
        self.cur
    }

    fn accept_policy(&self) -> MaskAccept {
        MaskAccept::AdoptIfCurrentNonFinite
    }

    fn cancel_policy(&self) -> MaskCancel {
        MaskCancel::AbortEvery64
    }

    fn propose(&mut self, rng: &mut CausalRng) -> u64 {
        let (cmask, lmask, rejected) =
            propose_dbn(&self.cmask, &self.lmask, self.p, self.max_lag, rng);
        self.pending_c = cmask;
        self.pending_l = lmask;
        rejected
    }

    fn proposed_score(&mut self) -> Option<f64> {
        score_dbn_template(&self.pending_c, &self.pending_l, self.target, &mut self.cache)
    }

    fn commit(&mut self, score: f64) {
        self.cmask.clone_from(&self.pending_c);
        self.lmask.clone_from(&self.pending_l);
        self.cur = score;
    }

    fn sample(&self) -> (AdjacencyMask, LagMask) {
        (self.cmask.clone(), self.lmask.clone())
    }
}

fn propose_dbn(
    cmask: &AdjacencyMask,
    lmask: &LagMask,
    p: usize,
    max_lag: u32,
    rng: &mut antecedent_core::CausalRng,
) -> (AdjacencyMask, LagMask, u64) {
    let mut rejected = 0u64;
    if max_lag == 0 || rng.next_f64() < 0.5 {
        // Flip a contemporaneous directed edge.
        let i = crate::indexing::bounded_index(rng.next_u64(), p);
        let j = crate::indexing::bounded_index(rng.next_u64(), p);
        if i == j {
            return (cmask.clone(), lmask.clone(), 0);
        }
        let on = cmask.has_edge(p, i, j);
        let mut prop = cmask.clone();
        prop.set_edge(p, i, j, !on);
        if mask_is_dag(&prop, p) {
            (prop, lmask.clone(), 0)
        } else {
            rejected += 1;
            (cmask.clone(), lmask.clone(), rejected)
        }
    } else {
        // Flip a lag edge.
        let n_lag_bits = (max_lag as usize) * p * p;
        let b = crate::indexing::bounded_index(rng.next_u64(), n_lag_bits.max(1));
        let b = crate::indexing::dense_u32(b);
        let prop = lmask.clone().with_bit(b, !lmask.bit(b));
        (cmask.clone(), prop, 0)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn temporal_template_conversion_polls_and_handles_empty_variables() {
        let vars = [antecedent_core::VariableId::from_raw(0)];
        let mut checks = 0;
        let result =
            super::temporal_dag_from_dbn_atoms_cancellable(0u64, 0u64, 1, 100, &vars, || {
                checks += 1;
                checks >= 4
            })
            .unwrap();
        assert!(result.is_none());
        let empty =
            super::temporal_dag_from_dbn_atoms_cancellable(0u64, 0u64, 0, u32::MAX, &[], || false)
                .unwrap();
        assert!(empty.is_some());
        assert!(
            super::temporal_pag_from_dbn_atoms_cancellable(0u64, 0u64, 0u64, 1, 1, &vars, || true)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn temporal_template_converters_refuse_out_of_range_lag_bits() {
        let variables = [0, 1, 2, 3].map(VariableId::from_raw);
        for (n_vars, max_lag, bits) in
            [(0, 1, 0), (2, 0, 0), (2, 1, 4), (4, 4, 64), (3, 9, 81), (4, 16, 256)]
        {
            let vars = &variables[..n_vars];
            let valid =
                if bits > 0 { LagMask::EMPTY.with_bit(bits - 1, true) } else { LagMask::EMPTY };
            let expected_edges = usize::from(bits > 0);
            assert_eq!(
                temporal_dag_from_dbn_atoms(0u64, &valid, n_vars, max_lag, vars)
                    .unwrap()
                    .edges()
                    .count(),
                expected_edges
            );
            assert_eq!(
                temporal_cpdag_from_dbn_atoms(0u64, &valid, n_vars, max_lag, vars)
                    .unwrap()
                    .edges()
                    .len(),
                expected_edges
            );
            assert_eq!(
                temporal_pag_from_dbn_atoms(0u64, &valid, 0u64, n_vars, max_lag, vars)
                    .unwrap()
                    .edges()
                    .len(),
                expected_edges
            );

            let invalid = valid.with_bit(bits, true);
            let errors = [
                (
                    "temporal_dag_from_dbn_atoms",
                    temporal_dag_from_dbn_atoms(0u64, &invalid, n_vars, max_lag, vars).unwrap_err(),
                ),
                (
                    "temporal_cpdag_from_dbn_atoms",
                    temporal_cpdag_from_dbn_atoms(0u64, &invalid, n_vars, max_lag, vars)
                        .unwrap_err(),
                ),
                (
                    "temporal_pag_from_dbn_atoms",
                    temporal_pag_from_dbn_atoms(0u64, &invalid, 0u64, n_vars, max_lag, vars)
                        .unwrap_err(),
                ),
            ];
            for (converter, error) in errors {
                let DiscoveryError::Data(antecedent_data::DataError::InvalidArgument { message }) =
                    error
                else {
                    panic!("expected invalid lag mask, got {error:?}");
                };
                assert_eq!(
                    message,
                    format!(
                        "{converter}: lagged mask sets bit {bits} outside the {bits}-bit template"
                    )
                );
            }
        }
    }

    #[test]
    fn temporal_template_converters_refuse_unaddressable_lag_layouts() {
        let variables = [0, 1].map(VariableId::from_raw);
        let errors = [
            temporal_dag_from_dbn_atoms(0u64, 0u64, 2, u32::MAX, &variables).unwrap_err(),
            temporal_cpdag_from_dbn_atoms(0u64, 0u64, 2, u32::MAX, &variables).unwrap_err(),
            temporal_pag_from_dbn_atoms(0u64, 0u64, 0u64, 2, u32::MAX, &variables).unwrap_err(),
        ];
        for error in errors {
            assert!(
                error
                    .to_string()
                    .ends_with("lagged edge bits of the template exceed u32 index space")
            );
        }
    }

    use super::*;
    use antecedent_core::{
        CausalSchemaBuilder, ExecutionContext, Lag, MeasurementSpec, RoleHint, SmallRoleSet,
        ValueType,
    };
    use antecedent_data::{
        Float64Column, OwnedColumn, OwnedColumnarStorage, SamplingRegularity, TimeIndex,
        ValidityBitmap,
    };

    fn lag1_series(n_obs: usize) -> (TimeSeriesData, Vec<VariableId>) {
        let mut b = CausalSchemaBuilder::new();
        for name in ["x", "y"] {
            b.add_variable(
                name,
                ValueType::Continuous,
                SmallRoleSet::from_hint(RoleHint::Context),
                None,
                None,
                MeasurementSpec::default(),
            )
            .unwrap();
        }
        let schema = b.build().unwrap();
        let vars: Vec<_> = (0..2).map(VariableId::from_raw).collect();
        let mut rng = antecedent_core::CausalRng::from_seed(99);
        let mut x = vec![0.0; n_obs];
        let mut y = vec![0.0; n_obs];
        x[0] = rng.next_f64() * 2.0 - 1.0;
        y[0] = rng.next_f64() * 2.0 - 1.0;
        for t in 1..n_obs {
            x[t] = 0.2 * (rng.next_f64() * 2.0 - 1.0);
            y[t] = 1.4 * x[t - 1] + 0.15 * (rng.next_f64() * 2.0 - 1.0);
        }
        let cols = vec![
            OwnedColumn::Float64(
                Float64Column::new(vars[0], Arc::from(x), ValidityBitmap::all_valid(n_obs))
                    .unwrap(),
            ),
            OwnedColumn::Float64(
                Float64Column::new(vars[1], Arc::from(y), ValidityBitmap::all_valid(n_obs))
                    .unwrap(),
            ),
        ];
        let storage = OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap();
        let data = TimeSeriesData::try_new(
            storage,
            TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: n_obs },
        )
        .unwrap();
        (data, vars)
    }

    fn one_series(n_obs: usize) -> (TimeSeriesData, Vec<VariableId>) {
        let mut b = CausalSchemaBuilder::new();
        b.add_variable(
            "x",
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::Context),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
        let schema = b.build().unwrap();
        let vars = vec![VariableId::from_raw(0)];
        let mut rng = antecedent_core::CausalRng::from_seed(3);
        let mut x = vec![0.0; n_obs];
        x[0] = rng.next_f64() * 2.0 - 1.0;
        for t in 1..n_obs {
            x[t] = 0.2 * x[t - 1] + 0.15 * (rng.next_f64() * 2.0 - 1.0);
        }
        let cols = vec![OwnedColumn::Float64(
            Float64Column::new(vars[0], Arc::from(x), ValidityBitmap::all_valid(n_obs)).unwrap(),
        )];
        let storage = OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap();
        let data = TimeSeriesData::try_new(
            storage,
            TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: n_obs },
        )
        .unwrap();
        (data, vars)
    }

    #[test]
    fn invalid_public_edge_inclusion_is_refused_before_dbn_scoring() {
        let (data, vars) = lag1_series(30);
        for value in [f64::NAN, f64::INFINITY, 0.0, 1.0, -0.1, 1.1] {
            let prior = GraphPrior { edge_inclusion: Some(value), ..GraphPrior::uniform() };
            let error = DbnPosterior::new(1)
                .run_kernel(
                    &data,
                    &vars,
                    &prior,
                    GraphScoreFamily::GaussianBic,
                    &ExecutionContext::for_tests(1),
                )
                .unwrap_err();
            assert!(
                matches!(error, DiscoveryError::Refused { code: "invalid_argument", message } if message.contains("Bernoulli edge prior"))
            );
        }
        assert!(GraphPrior::bernoulli_edges(0.5).unwrap().validate_edge_inclusion().is_ok());
        assert!(GraphPrior::uniform().validate_edge_inclusion().is_ok());
    }

    #[test]
    fn invalid_public_edge_inclusion_is_refused_by_every_static_entrypoint() {
        let x = [0.0, 1.0, 2.0, 3.0];
        let y = [0.0, 1.0, 0.0, 2.0];
        let data = antecedent_data::TabularData::from_f64_columns([
            ("x", x.as_slice()),
            ("y", y.as_slice()),
        ])
        .unwrap();
        let vars = [VariableId::from_raw(0), VariableId::from_raw(1)];
        let prior = GraphPrior { edge_inclusion: Some(f64::NAN), ..GraphPrior::uniform() };
        let ctx = ExecutionContext::for_tests(1);
        let mut ws = crate::DiscoveryWorkspace::default();
        let family = GraphScoreFamily::GaussianBic;
        let results = [
            crate::ExactDagPosterior::new().run_kernel(&data, &vars, &prior, family, &mut ws, &ctx),
            crate::OrderMcmc::new().run_kernel(&data, &vars, &prior, family, &mut ws, &ctx),
            crate::StructureMcmc::new().run_kernel(&data, &vars, &prior, family, &mut ws, &ctx),
            crate::CiScreenedPosterior::new()
                .run_kernel(&data, &vars, &prior, family, &mut ws, &ctx),
        ];
        for result in results {
            assert!(
                matches!(result, Err(DiscoveryError::Refused { code: "invalid_argument", message }) if message.contains("Bernoulli edge prior"))
            );
        }
        assert!(matches!(crate::exact_dag_marginals(&data, &vars, &prior, family, &ctx),
            Err(DiscoveryError::Refused { code: "invalid_argument", message }) if message.contains("Bernoulli edge prior")));
    }

    #[test]
    fn dbn_prior_range_and_static_template_are_honored() {
        let (data, vars) = lag1_series(80);
        let ctx = ExecutionContext::for_tests(1);
        let run = |engine: &DbnPosterior, prior: &GraphPrior| {
            engine.run_kernel(&data, &vars, prior, GraphScoreFamily::GaussianBic, &ctx)
        };
        let unqualified = run(&DbnPosterior::new(1), &GraphPrior::uniform()).unwrap();
        assert!(unqualified.lagged_edge_marginals().unwrap()[1] > 0.0);
        let static_post = run(&DbnPosterior::new(0), &GraphPrior::uniform()).unwrap();
        assert_eq!(static_post.max_lag(), Some(0));
        assert!(static_post.lagged_edge_marginals().unwrap().is_empty());

        let mut constraints = crate::constraints::DiscoveryConstraints::default();
        constraints.temporal.min_lag = Lag::from_raw(1);
        constraints.temporal.max_lag = Lag::from_raw(1);
        let prior = GraphPrior::uniform().with_constraints(constraints.clone());
        let exact = run(&DbnPosterior::new(2), &prior).unwrap();
        assert!(exact.edge_marginals().iter().all(|&v| v == 0.0));
        assert!(exact.lagged_edge_marginals().unwrap()[4..].iter().all(|&v| v == 0.0));

        // MCMC and exact share the scoring predicate; test both proposals directly so the
        // assertion does not depend on MCMC diagnostics or random convergence.
        let (score_data, _) =
            build_lagged_score_data(std::slice::from_ref(&data), &vars, 2).unwrap();
        let target = DbnTarget {
            p: 2,
            max_lag: 2,
            data: &score_data,
            prior: &prior,
            variables: &vars,
            score_family: GraphScoreFamily::GaussianBic,
            pair_logs: None,
        };
        let mut cache = target.score_cache();
        let mut contemp = AdjacencyMask::EMPTY;
        contemp.set_edge(2, 0, 1, true);
        assert!(score_dbn_template(&contemp, &LagMask::EMPTY, &target, &mut cache).is_none());
        let lag2 = LagMask::EMPTY.with_bit(lag_bit(2, 2, 2, 0, 1), true);
        assert!(score_dbn_template(&AdjacencyMask::EMPTY, &lag2, &target, &mut cache).is_none());
        let lag1 = LagMask::EMPTY.with_bit(lag_bit(2, 2, 1, 0, 1), true);
        assert!(score_dbn_template(&AdjacencyMask::EMPTY, &lag1, &target, &mut cache).is_some());

        let mut rng = antecedent_core::CausalRng::from_seed(4);
        for _ in 0..100 {
            let (_, lag, _) = propose_dbn(&AdjacencyMask::EMPTY, &LagMask::EMPTY, 2, 0, &mut rng);
            assert_eq!(lag.set_bits().count(), 0);
        }
        constraints.temporal.min_lag = Lag::from_raw(2);
        assert!(
            run(
                &DbnPosterior::new(2),
                &GraphPrior::uniform().with_constraints(constraints.clone())
            )
            .is_err()
        );
        constraints.temporal.max_lag = Lag::from_raw(2);
        constraints.required = Arc::from([crate::result::LaggedLink {
            source: vars[0],
            source_lag: Lag::from_raw(2),
            target: vars[1],
            target_lag: Lag::CONTEMPORANEOUS,
        }]);
        assert!(
            run(&DbnPosterior::new(1), &GraphPrior::uniform().with_constraints(constraints))
                .is_err()
        );
    }

    #[test]
    fn dbn_mcmc_emits_atoms_in_deterministic_paired_order() {
        let (data, vars) = multi_parent_lag_series(260);
        let engine = DbnPosterior::new(1).with_force_mcmc(true).with_mcmc_schedule(2, 300, 4000);
        // Reuse a fixture whose required-edge support gives stable diagnostics;
        // the assertion concerns publication order rather than chain calibration.
        let prior =
            GraphPrior::uniform().with_constraints(crate::constraints::DiscoveryConstraints {
                temporal: crate::constraints::TemporalConstraints {
                    min_lag: Lag::from_raw(1),
                    max_lag: Lag::from_raw(1),
                },
                required: Arc::from([0usize, 2usize].map(|from| crate::result::LaggedLink {
                    source: vars[from],
                    source_lag: Lag::from_raw(1),
                    target: vars[1],
                    target_lag: Lag::CONTEMPORANEOUS,
                })),
                ..Default::default()
            });
        let run = || {
            engine
                .run_kernel(
                    &data,
                    &vars,
                    &prior,
                    GraphScoreFamily::GaussianBic,
                    &ExecutionContext::for_tests(3),
                )
                .unwrap()
        };
        let a = run();
        let b = run();
        assert_eq!(a.atoms(), b.atoms());
        assert_eq!(a.lag_masks(), b.lag_masks());
        assert_eq!(a.weights(), b.weights());
        let keys: Vec<_> = a.atoms().iter().zip(a.lag_masks().unwrap().iter()).collect();
        assert!(keys.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn dbn_recovers_lag1_edge() {
        let (data, vars) = lag1_series(200);
        let eng = DbnPosterior::new(1);
        let prior =
            GraphPrior::uniform().with_constraints(crate::constraints::DiscoveryConstraints {
                temporal: crate::constraints::TemporalConstraints {
                    max_lag: Lag::from_raw(1),
                    min_lag: Lag::from_raw(1),
                },
                ..Default::default()
            });
        let post = eng
            .run_kernel(
                &data,
                &vars,
                &prior,
                GraphScoreFamily::GaussianBic,
                &ExecutionContext::for_tests(1),
            )
            .unwrap();
        assert_eq!(post.max_lag(), Some(1));
        let lagged = post.lagged_edge_marginals().unwrap();
        // lag-1 bit for from=0 → to=1 is index 0*4 + 0*2 + 1 = 1
        assert!(lagged[1] > 0.4, "P(x_{{t-1}}→y_t)={}", lagged[1]);
    }

    /// Two-variable series where the only dependence is at lag 2 (`y_t = f(x_{t-2})`,
    /// no lag-1 dependence). Exercises the `max_lag ≥ 2` branch and the `block =
    /// (lag - 1) * p * p` offset in [`lag_bit`] for `lag > 1`, which the lag-1-only
    /// `dbn_recovers_lag1_edge` test above can never touch.
    fn lag2_series(n_obs: usize) -> (TimeSeriesData, Vec<VariableId>) {
        let mut b = CausalSchemaBuilder::new();
        for name in ["x", "y"] {
            b.add_variable(
                name,
                ValueType::Continuous,
                SmallRoleSet::from_hint(RoleHint::Context),
                None,
                None,
                MeasurementSpec::default(),
            )
            .unwrap();
        }
        let schema = b.build().unwrap();
        let vars: Vec<_> = (0..2).map(VariableId::from_raw).collect();
        let mut rng = antecedent_core::CausalRng::from_seed(101);
        let mut x = vec![0.0; n_obs];
        let mut y = vec![0.0; n_obs];
        x[0] = rng.next_f64() * 2.0 - 1.0;
        x[1] = rng.next_f64() * 2.0 - 1.0;
        y[0] = rng.next_f64() * 2.0 - 1.0;
        y[1] = rng.next_f64() * 2.0 - 1.0;
        for t in 2..n_obs {
            x[t] = 0.2 * (rng.next_f64() * 2.0 - 1.0);
            y[t] = 1.4 * x[t - 2] + 0.15 * (rng.next_f64() * 2.0 - 1.0);
        }
        let cols = vec![
            OwnedColumn::Float64(
                Float64Column::new(vars[0], Arc::from(x), ValidityBitmap::all_valid(n_obs))
                    .unwrap(),
            ),
            OwnedColumn::Float64(
                Float64Column::new(vars[1], Arc::from(y), ValidityBitmap::all_valid(n_obs))
                    .unwrap(),
            ),
        ];
        let storage = OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap();
        let data = TimeSeriesData::try_new(
            storage,
            TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: n_obs },
        )
        .unwrap();
        (data, vars)
    }

    #[test]
    fn dbn_recovers_lag2_edge() {
        let (data, vars) = lag2_series(220);
        let eng = DbnPosterior::new(2);
        let prior =
            GraphPrior::uniform().with_constraints(crate::constraints::DiscoveryConstraints {
                temporal: crate::constraints::TemporalConstraints {
                    max_lag: Lag::from_raw(2),
                    min_lag: Lag::from_raw(2),
                },
                ..Default::default()
            });
        let post = eng
            .run_kernel(
                &data,
                &vars,
                &prior,
                GraphScoreFamily::GaussianBic,
                &ExecutionContext::for_tests(1),
            )
            .unwrap();
        assert_eq!(post.max_lag(), Some(2));
        let lagged = post.lagged_edge_marginals().unwrap();
        let p = 2usize;
        let idx_lag1_xy = lag_bit(p, 2, 1, 0, 1) as usize;
        let idx_lag2_xy = lag_bit(p, 2, 2, 0, 1) as usize;
        assert!(
            lagged[idx_lag2_xy] > 0.4,
            "P(x_{{t-2}}→y_t)={} (index {idx_lag2_xy})",
            lagged[idx_lag2_xy]
        );
        // The spurious lag-1 edge on the same (x, y) pair must not be inflated by an
        // indexing mix-up between the lag-1 and lag-2 blocks.
        assert!(
            lagged[idx_lag1_xy] < lagged[idx_lag2_xy],
            "lag-1 marginal ({}) should not exceed the true lag-2 edge ({})",
            lagged[idx_lag1_xy],
            lagged[idx_lag2_xy]
        );
    }

    /// Three-variable series where `y_t` depends on *two* distinct lag-1 parents
    /// (`x_{t-1}` and `z_{t-1}`). Exercises the `from` component of [`lag_bit`] so a
    /// target with multiple lagged parents doesn't collide bits between sources.
    /// Scoring a template from its targets' tables gives the full template score bit for bit,
    /// refusals included, for every template on two variables at lags one and two and on three
    /// variables at lag one, under a uniform prior, a Bernoulli edge prior, a positive minimum
    /// lag, a forbidden lag edge and a parent cap.
    #[test]
    fn target_tables_score_every_template_as_the_full_score_does() {
        let (two, two_vars) = lag1_series(60);
        let (three, three_vars) = multi_parent_lag_series(80);
        let mut compared = 0usize;
        let mut refused = 0usize;
        for (data, vars, lags) in
            [(&two, &two_vars, &[1u32, 2][..]), (&three, &three_vars, &[1][..])]
        {
            let p = vars.len();
            let mut priors = vec![GraphPrior::uniform(), GraphPrior::bernoulli_edges(0.3).unwrap()];
            let mut lagged_only = crate::constraints::DiscoveryConstraints::default();
            lagged_only.temporal.min_lag = Lag::from_raw(1);
            lagged_only.temporal.max_lag = Lag::from_raw(1);
            priors.push(GraphPrior::uniform().with_constraints(lagged_only));
            let forbidding = crate::constraints::DiscoveryConstraints {
                forbidden: Arc::from([crate::result::LaggedLink {
                    source: vars[0],
                    source_lag: Lag::from_raw(1),
                    target: vars[1],
                    target_lag: Lag::CONTEMPORANEOUS,
                }]),
                max_parents: Some(1),
                ..Default::default()
            };
            priors.push(GraphPrior::uniform().with_constraints(forbidding));
            for &max_lag in lags {
                let (score_data, _) =
                    build_lagged_score_data(std::slice::from_ref(data), vars, max_lag).unwrap();
                for prior in &priors {
                    let target = DbnTarget {
                        p,
                        max_lag,
                        data: &score_data,
                        prior,
                        variables: vars,
                        score_family: GraphScoreFamily::GaussianBic,
                        pair_logs: None,
                    };
                    let mut cache = target.score_cache();
                    let n_lag_bits = max_lag as usize * p * p;
                    for cmask in enumerate_unique_dags(p) {
                        let terms = TemplateTerms::build(&cmask, &target, &mut cache).unwrap();
                        for word in 0..1u64 << n_lag_bits {
                            let lmask = LagMask::from_word(word);
                            let full = score_dbn_template(&cmask, &lmask, &target, &mut cache);
                            let tabled = terms.as_ref().and_then(|t| t.score(&lmask, &target));
                            assert_eq!(full.map(f64::to_bits), tabled.map(f64::to_bits));
                            compared += 1;
                            refused += usize::from(full.is_none());
                        }
                    }
                }
            }
        }
        assert!(compared > 10_000 && refused > 0, "{compared} templates, {refused} refused");
    }

    fn multi_parent_lag_series(n_obs: usize) -> (TimeSeriesData, Vec<VariableId>) {
        let mut b = CausalSchemaBuilder::new();
        for name in ["x", "y", "z"] {
            b.add_variable(
                name,
                ValueType::Continuous,
                SmallRoleSet::from_hint(RoleHint::Context),
                None,
                None,
                MeasurementSpec::default(),
            )
            .unwrap();
        }
        let schema = b.build().unwrap();
        let vars: Vec<_> = (0..3).map(VariableId::from_raw).collect();
        let mut rng = antecedent_core::CausalRng::from_seed(202);
        let mut x = vec![0.0; n_obs];
        let mut y = vec![0.0; n_obs];
        let mut z = vec![0.0; n_obs];
        x[0] = rng.next_f64() * 2.0 - 1.0;
        y[0] = rng.next_f64() * 2.0 - 1.0;
        z[0] = rng.next_f64() * 2.0 - 1.0;
        for t in 1..n_obs {
            x[t] = 0.2 * (rng.next_f64() * 2.0 - 1.0);
            z[t] = 0.2 * (rng.next_f64() * 2.0 - 1.0);
            y[t] = 0.9 * x[t - 1] + 0.9 * z[t - 1] + 0.15 * (rng.next_f64() * 2.0 - 1.0);
        }
        let cols = vec![
            OwnedColumn::Float64(
                Float64Column::new(vars[0], Arc::from(x), ValidityBitmap::all_valid(n_obs))
                    .unwrap(),
            ),
            OwnedColumn::Float64(
                Float64Column::new(vars[1], Arc::from(y), ValidityBitmap::all_valid(n_obs))
                    .unwrap(),
            ),
            OwnedColumn::Float64(
                Float64Column::new(vars[2], Arc::from(z), ValidityBitmap::all_valid(n_obs))
                    .unwrap(),
            ),
        ];
        let storage = OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap();
        let data = TimeSeriesData::try_new(
            storage,
            TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: n_obs },
        )
        .unwrap();
        (data, vars)
    }

    #[test]
    fn dbn_recovers_multi_parent_lag_edges() {
        let (data, vars) = multi_parent_lag_series(260);
        let eng = DbnPosterior::new(1);
        let prior =
            GraphPrior::uniform().with_constraints(crate::constraints::DiscoveryConstraints {
                temporal: crate::constraints::TemporalConstraints {
                    max_lag: Lag::from_raw(1),
                    min_lag: Lag::from_raw(1),
                },
                ..Default::default()
            });
        let post = eng
            .run_kernel(
                &data,
                &vars,
                &prior,
                GraphScoreFamily::GaussianBic,
                &ExecutionContext::for_tests(1),
            )
            .unwrap();
        assert_eq!(post.max_lag(), Some(1));
        let lagged = post.lagged_edge_marginals().unwrap();
        let p = 3usize;
        // x=0, y=1, z=2.
        let idx_x_to_y = lag_bit(p, 1, 1, 0, 1) as usize;
        let idx_z_to_y = lag_bit(p, 1, 1, 2, 1) as usize;
        assert!(
            lagged[idx_x_to_y] > 0.4,
            "P(x_{{t-1}}→y_t)={} (index {idx_x_to_y})",
            lagged[idx_x_to_y]
        );
        assert!(
            lagged[idx_z_to_y] > 0.4,
            "P(z_{{t-1}}→y_t)={} (index {idx_z_to_y})",
            lagged[idx_z_to_y]
        );
    }

    /// A forbidden *lagged* edge must carry zero posterior mass.
    ///
    /// `log_prior_mask` only screens the contemporaneous mask, and
    /// `edge_forbidden`/`edge_required` build their `LaggedLink` through `static_link`, which
    /// pins both endpoints to `Lag::CONTEMPORANEOUS` — so they structurally cannot express a
    /// constraint on a lag > 0 edge. The lag-edge loop applied only `max_parents`, making
    /// `forbidden` a complete no-op for this engine. This is the same fixture as
    /// `dbn_recovers_multi_parent_lag_edges`, where `x_{t-1} → y_t` is strongly supported by
    /// the data, so the constraint has to actively suppress it.
    #[test]
    fn dbn_honors_forbidden_lagged_edge() {
        let (data, vars) = multi_parent_lag_series(260);
        let eng = DbnPosterior::new(1);
        let mut constraints = crate::constraints::DiscoveryConstraints {
            temporal: crate::constraints::TemporalConstraints {
                max_lag: Lag::from_raw(1),
                min_lag: Lag::from_raw(1),
            },
            ..Default::default()
        };
        constraints.forbidden = Arc::from([crate::result::LaggedLink {
            source: vars[0],
            source_lag: Lag::from_raw(1),
            target: vars[1],
            target_lag: Lag::CONTEMPORANEOUS,
        }]);
        let prior = GraphPrior::uniform().with_constraints(constraints);
        let post = eng
            .run_kernel(
                &data,
                &vars,
                &prior,
                GraphScoreFamily::GaussianBic,
                &ExecutionContext::for_tests(1),
            )
            .unwrap();
        let lagged = post.lagged_edge_marginals().unwrap();
        let p = 3usize;
        let idx_x_to_y = lag_bit(p, 1, 1, 0, 1) as usize;
        let idx_z_to_y = lag_bit(p, 1, 1, 2, 1) as usize;
        assert!(
            lagged[idx_x_to_y] == 0.0,
            "forbidden x_{{t-1}}→y_t still carries mass {}",
            lagged[idx_x_to_y]
        );
        // The unconstrained sibling must survive, so this is a targeted ban and not a
        // collapse of the whole lagged posterior.
        assert!(
            lagged[idx_z_to_y] > 0.4,
            "P(z_{{t-1}}→y_t)={} should be unaffected",
            lagged[idx_z_to_y]
        );
    }

    /// With two required lagged edges no single-bit flip from the empty template reaches the
    /// constrained support, so a sampler that starts empty never moves. Starting on the
    /// required-edge template, every draw contains both edges, and the reported Monte-Carlo
    /// error of an indicator that never varies is exactly zero.
    #[test]
    fn dbn_mcmc_starts_inside_required_edge_support() {
        let (data, vars) = multi_parent_lag_series(260);
        let eng = DbnPosterior::new(1).with_force_mcmc(true).with_mcmc_schedule(2, 300, 4000);
        let mut constraints = crate::constraints::DiscoveryConstraints {
            temporal: crate::constraints::TemporalConstraints {
                max_lag: Lag::from_raw(1),
                min_lag: Lag::from_raw(1),
            },
            ..Default::default()
        };
        constraints.required = Arc::from([
            crate::result::LaggedLink {
                source: vars[0],
                source_lag: Lag::from_raw(1),
                target: vars[1],
                target_lag: Lag::CONTEMPORANEOUS,
            },
            crate::result::LaggedLink {
                source: vars[2],
                source_lag: Lag::from_raw(1),
                target: vars[1],
                target_lag: Lag::CONTEMPORANEOUS,
            },
        ]);
        let prior = GraphPrior::uniform().with_constraints(constraints);
        let post = eng
            .run_kernel(
                &data,
                &vars,
                &prior,
                GraphScoreFamily::GaussianBic,
                &ExecutionContext::for_tests(3),
            )
            .unwrap();
        let p = 3usize;
        let lagged = post.lagged_edge_marginals().unwrap();
        let mcse = post.lagged_edge_mcse().expect("MCMC posterior reports edge MCSE");
        for from in [0usize, 2] {
            let b = lag_bit(p, 1, 1, from, 1) as usize;
            assert!((lagged[b] - 1.0).abs() < 1e-12, "required edge marginal {}", lagged[b]);
            assert_eq!(mcse[b].abs().to_bits(), 0.0_f64.to_bits());
        }
    }

    #[test]
    fn exact_budget_keeps_the_earlier_exact_cases_and_drops_wide_spaces() {
        // Every shape the earlier rule (p <= 4, max_lag <= 2, <= 10 lag bits) enumerated.
        for (p, max_lag) in [(1usize, 1usize), (1, 2), (2, 1), (2, 2), (3, 1)] {
            assert!(exact_fits_budget(p, max_lag * p * p), "p={p} lag={max_lag}");
        }
        // The earlier rule sent these to MCMC and they stay there.
        assert!(!exact_fits_budget(3, 18));
        assert!(!exact_fits_budget(4, 16));
        assert!(!exact_fits_budget(5, 25));
        assert!(!exact_fits_budget(6, 1));
        assert!(!exact_fits_budget(1, 64));
        assert!(!exact_fits_budget(2, usize::MAX));
        assert!(!exact_fits_budget(7, 1));
        assert!(!exact_fits_budget(1, 14));
    }

    #[test]
    fn a_lag_mask_wider_than_a_word_counts_by_bits() {
        let mut mask = LagMask::EMPTY;
        for bit in 0..64 {
            mask.set_bit(bit, true);
        }
        assert!(increment_lag_mask(&mut mask, 70));
        assert!(mask.bit(64));
        assert!((0..64).all(|bit| !mask.bit(bit)));
        assert!(!increment_lag_mask(&mut mask, 0));
    }

    #[test]
    fn a_declared_lag_space_past_the_pool_is_a_receipt() {
        let (data, vars) = one_series(70);
        let ctx = ExecutionContext::for_tests(1);
        let err = DbnPosterior::new(64)
            .with_template_limit(u64::MAX)
            .run_kernel(&data, &vars, &GraphPrior::uniform(), GraphScoreFamily::GaussianBic, &ctx)
            .unwrap_err();
        let text = err.to_string();
        assert!(text.contains("exact DBN templates"), "{text}");
        assert!(text.contains("search.operations") || text.contains("search.memory"), "{text}");
        assert!(!text.contains("order MCMC"), "{text}");
    }

    #[test]
    fn a_declared_template_limit_applies_to_the_default_exact_range() {
        let (data, vars) = one_series(20);
        let ctx = ExecutionContext::for_tests(1);
        let run = |limit| {
            DbnPosterior::new(1).with_template_limit(limit).run_kernel(
                &data,
                &vars,
                &GraphPrior::uniform(),
                GraphScoreFamily::GaussianBic,
                &ctx,
            )
        };
        let error = run(1).unwrap_err().to_string();
        assert!(error.contains("exact DBN templates"), "{error}");
        let posterior = run(2).unwrap();
        assert_eq!(posterior.weights().len(), 2);
    }

    #[test]
    fn a_declared_template_product_that_fits_is_exact() {
        let (data, vars) = one_series(20);
        let mut ctx = ExecutionContext::for_tests(1);
        // One contemporaneous DAG and 2^14 lag sets: past the default template declaration,
        // inside a pool that holds 16384 * 32 bytes.
        let bytes = 16_384u64 * 32;
        ctx.set_memory_limit(Some(bytes));
        let posterior = DbnPosterior::new(14)
            .with_template_limit(16_384)
            .run_kernel(&data, &vars, &GraphPrior::uniform(), GraphScoreFamily::GaussianBic, &ctx)
            .unwrap();
        assert!(posterior.weights().iter().sum::<f64>() > 0.0);
        assert!(posterior.lag_masks().is_some() || posterior.lagged_edge_marginals().is_some());
    }

    #[test]
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the fixture uses bounded graph and dataset sizes"
    )]
    fn lag_templates_wider_than_a_word_build_graphs_and_marginals() {
        let n_vars = 3usize;
        let max_lag = 9u32;
        let variables: Vec<_> = (0..n_vars as u32).map(VariableId::from_raw).collect();
        // Lag 9, 2 -> 1 sits at bit 8 * 9 + 2 * 3 + 1 = 79, past the first word.
        let high = lag_bit(n_vars, max_lag, 9, 2, 1);
        assert_eq!(high, 79);
        let lmask =
            LagMask::EMPTY.with_bit(lag_bit(n_vars, max_lag, 1, 0, 1), true).with_bit(high, true);
        assert!(has_lag_edge(&lmask, n_vars, max_lag, 9, 2, 1));
        assert!(!has_lag_edge(&lmask, n_vars, max_lag, 9, 1, 2));
        temporal_dag_from_dbn_atoms(0u64, lmask.clone(), n_vars, max_lag, &variables).unwrap();
        let graph =
            temporal_cpdag_from_dbn_atoms(0u64, &lmask, n_vars, max_lag, &variables).unwrap();
        // x_{t-1}, y_t and z_{t-9}.
        assert_eq!(graph.nodes().len(), 3);
        let marginals = accumulate_lagged_marginals(
            n_vars,
            max_lag,
            &[0.25, 0.75],
            &[lmask, LagMask::EMPTY.with_bit(high, true)],
        );
        assert_eq!(marginals.len(), 81);
        assert!((marginals[high as usize] - 1.0).abs() < 1e-12);
        assert!((marginals[1] - 0.25).abs() < 1e-12);
    }

    #[test]
    fn a_lag_proposal_can_flip_a_bit_past_the_first_word() {
        let mut rng = antecedent_core::CausalRng::from_seed(5);
        let (cmask, lmask) = (AdjacencyMask::EMPTY, LagMask::EMPTY);
        let mut seen_high = false;
        for _ in 0..2000 {
            let (c, l, rejected) = propose_dbn(&cmask, &lmask, 3, 9, &mut rng);
            assert_eq!(rejected, 0);
            assert!(mask_is_dag(&c, 3));
            seen_high |= l.set_bits().any(|b| b >= 64);
        }
        assert!(seen_high);
    }
}
