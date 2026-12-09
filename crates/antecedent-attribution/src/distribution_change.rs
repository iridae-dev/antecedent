//! Distribution-change attribution (Budhathoki, Janzing, Bloebaum & Ng 2021).
//!
//! Fits mechanisms on baseline and comparison populations, then attributes the
//! change in the outcome marginal to mechanism replacements via Shapley values
//! (Budhathoki et al. 2021).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::{Arc, OnceLock};

#[cfg(test)]
use antecedent_core::VariableId;
use antecedent_core::{
    AttributionComponents, ChangeAttributionQuery, ComponentId, ExecutionContext, StreamDomain,
};
use antecedent_data::{TableView, TabularData};
use antecedent_graph::{BitSet, DenseNodeId, GraphWorkspace};
use antecedent_model::{
    CompiledCausalModel, CompiledMechanismStore, MechanismRegistry, MechanismSlot,
    MechanismWorkspace, ParentBatch, SelectionPolicy,
};

use crate::change_common::{
    ChangeAllocation, ChangeOptions, DISTRIBUTION_STREAM, run_change_allocation,
    sample_outcome_law, stream_tag, total_change,
};
use crate::coalition::{Coalition, full_coalition_mask};
use crate::error::AttributionError;
use crate::prep::{require_mechanism_or_joint, resolve_change_populations, resolve_outcome_dense};
use crate::result::ChangeAttributionResult;
use crate::shapley::CoalitionPayoff;

pub use crate::change_common::DifferenceMeasure;

/// Options for distribution-change attribution.
#[derive(Clone, Debug)]
pub struct DistributionChangeOptions {
    /// Difference measure on the outcome samples.
    pub measure: DifferenceMeasure,
    /// Draws per coalition: at least one for means, two for variance or Gaussian KL.
    pub n_samples: usize,
    /// RNG seed for sampling.
    pub seed: u64,
}

impl Default for DistributionChangeOptions {
    fn default() -> Self {
        let o = ChangeOptions::default_mean();
        Self { measure: o.measure, n_samples: o.n_samples, seed: o.seed }
    }
}

/// Attribute distributional change between baseline and comparison populations.
///
/// `graph_model` supplies structure; mechanisms are fit separately on each
/// population subset. Only mechanism components that are ancestors of the
/// outcome (inclusive) participate, unless `query.components` restricts further.
///
/// # Errors
///
/// Query validation, fit/sample failures, or Shapley size limits.
pub fn distribution_change(
    graph_model: &CompiledCausalModel,
    data: &TabularData,
    query: &ChangeAttributionQuery,
    options: &DistributionChangeOptions,
    ctx: &ExecutionContext,
) -> Result<ChangeAttributionResult, AttributionError> {
    crate::change_common::validate_change_sample_count(options.measure, options.n_samples)?;
    validate_distribution_change_query(query)?;
    let (baseline_data, comparison_data) = resolve_change_populations(data, query)?;
    distribution_change_on_populations(
        graph_model,
        &baseline_data,
        &comparison_data,
        query,
        options,
        ctx,
    )
}

pub(crate) fn validate_distribution_change_query(
    query: &ChangeAttributionQuery,
) -> Result<(), AttributionError> {
    query.validate()?;
    require_mechanism_or_joint(query.components)?;
    if matches!(query.components, AttributionComponents::All) {
        return Err(AttributionError::unsupported(
            "AttributionComponents::All requires dual graphs; attribute a structure change with \
             AttributionComponents::Structure, or use InputsAndMechanisms for joint \
             input+mechanism change",
        ));
    }
    Ok(())
}

/// [`distribution_change`] plus the uncertainty from fitting the mechanisms on finite
/// populations: `replicates` row bootstraps of the two populations (each refits every mechanism
/// and recomputes the attribution with the same Shapley sampling seed), summarised as
/// percentile intervals at `level` in [`ChangeAttributionResult::fit_uncertainty`].
///
/// The point attribution is the ordinary one on the original populations. Replicates whose
/// refit fails are counted; when any fails the intervals are withheld rather than computed
/// from the survivors.
///
/// # Errors
///
/// As [`distribution_change`]; fewer than 2 replicates or a level outside `(0, 1)`;
/// [`AttributionError::Cancelled`] when the context is cancelled.
#[cfg(test)]
pub(crate) fn distribution_change_with_fit_uncertainty(
    graph_model: &CompiledCausalModel,
    data: &TabularData,
    query: &ChangeAttributionQuery,
    options: &DistributionChangeOptions,
    replicates: u32,
    level: f64,
    ctx: &ExecutionContext,
) -> Result<ChangeAttributionResult, AttributionError> {
    use antecedent_core::StreamDomain;
    use antecedent_data::TableView;

    use crate::population::subset_table;
    use crate::result::FitUncertainty;

    if replicates < 2 || !(level > 0.0 && level < 1.0) {
        return Err(AttributionError::invalid_input(
            "fit-uncertainty bootstrap needs >= 2 replicates and a level in (0, 1)",
        ));
    }
    crate::change_common::validate_change_sample_count(options.measure, options.n_samples)?;
    validate_distribution_change_query(query)?;
    let (baseline_data, comparison_data) = resolve_change_populations(data, query)?;
    let mut point = distribution_change_on_populations(
        graph_model,
        &baseline_data,
        &comparison_data,
        query,
        options,
        ctx,
    )?;
    let n_components = point.contributions.len();

    let resample = |source: &TabularData, rng: &mut antecedent_core::CausalRng| {
        let n = source.row_count();
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "next_f64() is in [0, 1), so the scaled draw is a non-negative index below n"
        )]
        let rows: Vec<usize> =
            (0..n).map(|_| ((rng.next_f64() * n as f64) as usize).min(n - 1)).collect();
        subset_table(source, &rows)
    };
    let outcomes = ctx.map_indexed(replicates as usize, |b, worker| {
        if worker.cancellation.is_cancelled() {
            return Err(AttributionError::Cancelled);
        }
        let mut rng = worker.rng.stream_for(
            StreamDomain::Attribution,
            antecedent_core::derive_stream(0xB007_5712, b as u64),
        );
        let refit = resample(&baseline_data, &mut rng).and_then(|base| {
            let cmp = resample(&comparison_data, &mut rng)?;
            distribution_change_on_populations(graph_model, &base, &cmp, query, options, worker)
        });
        match refit {
            Ok(result) if result.contributions.len() == n_components => Ok(Some((
                result.total_change,
                result.contributions.iter().map(|c| c.contribution).collect::<Vec<_>>(),
            ))),
            Err(AttributionError::Cancelled) => Err(AttributionError::Cancelled),
            _ => Ok(None),
        }
    })?;
    let failures = outcomes.iter().filter(|o| o.is_none()).count();
    let (lower, upper, total_interval) = if failures == 0 {
        let tail = 0.5 * (1.0 - level);
        let interval = |mut values: Vec<f64>| {
            values.sort_by(f64::total_cmp);
            (
                antecedent_kernels::quantile_type7_sorted(&values, tail),
                antecedent_kernels::quantile_type7_sorted(&values, 1.0 - tail),
            )
        };
        let draws: Vec<&(f64, Vec<f64>)> = outcomes.iter().flatten().collect();
        let per_component: Vec<(f64, f64)> =
            (0..n_components).map(|j| interval(draws.iter().map(|d| d.1[j]).collect())).collect();
        (
            Some(per_component.iter().map(|p| p.0).collect::<Arc<[f64]>>()),
            Some(per_component.iter().map(|p| p.1).collect::<Arc<[f64]>>()),
            Some(interval(draws.iter().map(|d| d.0).collect())),
        )
    } else {
        (None, None, None)
    };
    point.fit_uncertainty = Some(FitUncertainty {
        replicates,
        failures: u32::try_from(failures).unwrap_or(u32::MAX),
        level,
        lower,
        upper,
        total_interval,
    });
    Ok(point)
}

/// Row weights for refitting both populations of a change attribution with the mechanism
/// families held at the ones selected on the unweighted populations.
#[derive(Clone, Copy, Debug)]
pub enum PopulationRefit<'a> {
    /// One continuous (Dirichlet) weight vector per population: the Bayesian bootstrap.
    RowWeights {
        /// Weights of the resolved baseline rows.
        baseline: &'a [f64],
        /// Weights of the resolved comparison rows.
        comparison: &'a [f64],
    },
    /// One vector of bootstrap counts per population: the multinomial or block bootstrap.
    Counts {
        /// Counts of the resolved baseline rows.
        baseline: &'a [f64],
        /// Counts of the resolved comparison rows.
        comparison: &'a [f64],
    },
}

impl PopulationRefit<'_> {
    fn parts(&self) -> (&[f64], &[f64], bool) {
        match self {
            Self::RowWeights { baseline, comparison } => (baseline, comparison, false),
            Self::Counts { baseline, comparison } => (baseline, comparison, true),
        }
    }

    /// Weights of the baseline population.
    pub(crate) fn baseline(&self) -> &[f64] {
        self.parts().0
    }

    /// Weights of the comparison population.
    pub(crate) fn comparison(&self) -> &[f64] {
        self.parts().1
    }

    /// Whether the weights are counts (zero allowed) rather than positive row weights.
    pub(crate) fn is_counts(&self) -> bool {
        self.parts().2
    }
}

/// Refit `model` on `data` under `weights`, holding the selected `assignments`.
pub(crate) fn refit_under_weights(
    model: &CompiledCausalModel,
    data: &TabularData,
    assignments: &[antecedent_model::MechanismAssignment],
    weights: &[f64],
    counts: bool,
    ctx: &ExecutionContext,
) -> Result<CompiledMechanismStore, AttributionError> {
    let registry = MechanismRegistry::standard();
    Ok(if counts {
        registry.refit_frequency_weighted_polled_kernel(
            model,
            data,
            assignments,
            weights,
            &|| ctx.cancellation.is_cancelled(),
        )?
    } else {
        registry.refit_weighted_polled_kernel(model, data, assignments, weights, &|| {
            ctx.cancellation.is_cancelled()
        })?
    })
}

/// The mechanisms of both populations refit under `refit`, families held at the ones selected
/// on the unweighted populations.
pub(crate) fn refit_populations(
    graph_model: &CompiledCausalModel,
    baseline_data: &TabularData,
    comparison_data: &TabularData,
    refit: &PopulationRefit<'_>,
    ctx: &ExecutionContext,
) -> Result<(CompiledMechanismStore, CompiledMechanismStore), AttributionError> {
    if refit.baseline().len() != baseline_data.row_count()
        || refit.comparison().len() != comparison_data.row_count()
    {
        return Err(AttributionError::invalid_input(
            "attribution refit weights must match resolved population sizes",
        ));
    }
    let registry = MechanismRegistry::standard();
    let (_, baseline_assignments) =
        registry.assign_and_fit_kernel(graph_model, baseline_data, SelectionPolicy::BestScore)?;
    let (_, comparison_assignments) =
        registry.assign_and_fit_kernel(graph_model, comparison_data, SelectionPolicy::BestScore)?;
    let baseline = refit_under_weights(
        graph_model,
        baseline_data,
        &baseline_assignments,
        refit.baseline(),
        refit.is_counts(),
        ctx,
    )?;
    let comparison = refit_under_weights(
        graph_model,
        comparison_data,
        &comparison_assignments,
        refit.comparison(),
        refit.is_counts(),
        ctx,
    )?;
    Ok((baseline, comparison))
}

fn distribution_change_on_populations(
    graph_model: &CompiledCausalModel,
    baseline_data: &TabularData,
    comparison_data: &TabularData,
    query: &ChangeAttributionQuery,
    options: &DistributionChangeOptions,
    ctx: &ExecutionContext,
) -> Result<ChangeAttributionResult, AttributionError> {
    let (baseline_mechs, _) = MechanismRegistry::standard().assign_and_fit_kernel(
        graph_model,
        baseline_data,
        SelectionPolicy::BestScore,
    )?;
    let (comparison_mechs, _) = MechanismRegistry::standard().assign_and_fit_kernel(
        graph_model,
        comparison_data,
        SelectionPolicy::BestScore,
    )?;

    distribution_change_with_mechanisms(
        graph_model,
        baseline_mechs,
        comparison_mechs,
        query,
        options,
        None,
        ctx,
    )
}

/// Evaluate a mechanism attribution after refitting both populations under shared
/// Bayesian-bootstrap row weights. Mechanism families are selected once on the
/// unweighted populations and held fixed for these refits.
///
/// The two weight vectors correspond to the resolved baseline and comparison rows.
/// Within each population, one weight is shared by every mechanism factorization.
///
/// # Errors
/// Invalid weights, incompatible selected mechanisms, or attribution failures.
pub fn distribution_change_with_row_weights(
    graph_model: &CompiledCausalModel,
    data: &TabularData,
    query: &ChangeAttributionQuery,
    options: &DistributionChangeOptions,
    baseline_weights: &[f64],
    comparison_weights: &[f64],
    ctx: &ExecutionContext,
) -> Result<ChangeAttributionResult, AttributionError> {
    crate::change_common::validate_change_sample_count(options.measure, options.n_samples)?;
    validate_distribution_change_query(query)?;
    let (baseline_data, comparison_data) = resolve_change_populations(data, query)?;
    if baseline_weights.len() != baseline_data.row_count()
        || comparison_weights.len() != comparison_data.row_count()
    {
        return Err(AttributionError::invalid_input(
            "Bayesian attribution row weights must match resolved population sizes",
        ));
    }
    PreparedChangeRefit::from_populations(
        graph_model,
        baseline_data,
        comparison_data,
        query,
        options,
    )?
    .refit_row_weights_inner(baseline_weights, comparison_weights, false, ctx)
}

/// Evaluate a mechanism attribution after refitting both populations under
/// frequency weights (multinomial bootstrap counts). A count of zero drops that row
/// from the refit. Mechanism families are selected once on the unweighted
/// populations and held fixed, as on the Bayesian-bootstrap path.
///
/// # Errors
/// Counts of the wrong length, negative or all zero, incompatible selected
/// mechanisms, cancellation, or attribution failures.
pub fn distribution_change_with_frequency_weights(
    graph_model: &CompiledCausalModel,
    data: &TabularData,
    query: &ChangeAttributionQuery,
    options: &DistributionChangeOptions,
    baseline_counts: &[f64],
    comparison_counts: &[f64],
    ctx: &ExecutionContext,
) -> Result<ChangeAttributionResult, AttributionError> {
    crate::change_common::validate_change_sample_count(options.measure, options.n_samples)?;
    validate_distribution_change_query(query)?;
    let (baseline_data, comparison_data) = resolve_change_populations(data, query)?;
    check_frequency_lengths(&baseline_data, &comparison_data, baseline_counts, comparison_counts)?;
    PreparedChangeRefit::from_populations(
        graph_model,
        baseline_data,
        comparison_data,
        query,
        options,
    )?
    .refit_frequency_inner(baseline_counts, comparison_counts, false, ctx)
}

fn check_frequency_lengths(
    baseline: &TabularData,
    comparison: &TabularData,
    baseline_counts: &[f64],
    comparison_counts: &[f64],
) -> Result<(), AttributionError> {
    if baseline_counts.len() != baseline.row_count()
        || comparison_counts.len() != comparison.row_count()
    {
        return Err(AttributionError::invalid_input(
            "bootstrap attribution counts must match resolved population sizes",
        ));
    }
    Ok(())
}

/// Population rows and families prepared once for repeated weighted change refits.
///
/// Internal to compiled execution. Each draw still refits the same mechanisms and executes
/// the same allocation on its own weights.
#[doc(hidden)]
pub struct PreparedChangeRefit<'a> {
    model: &'a CompiledCausalModel,
    baseline: TabularData,
    comparison: TabularData,
    baseline_assignments: Vec<antecedent_model::MechanismAssignment>,
    comparison_assignments: Vec<antecedent_model::MechanismAssignment>,
    standard_normals: OnceLock<(u64, Arc<[f64]>)>,
    query: &'a ChangeAttributionQuery,
    options: &'a DistributionChangeOptions,
}

#[doc(hidden)]
#[deprecated(since = "3.1.0", note = "no supported use; removed in 4.0")]
pub type PreparedFrequencyChangeRefit<'a> = PreparedChangeRefit<'a>;

impl<'a> PreparedChangeRefit<'a> {
    /// Resolve both populations and select their standard mechanism families.
    /// # Errors
    /// Invalid change request, empty populations or failed family selection.
    pub fn new(
        graph_model: &'a CompiledCausalModel,
        data: &TabularData,
        query: &'a ChangeAttributionQuery,
        options: &'a DistributionChangeOptions,
    ) -> Result<Self, AttributionError> {
        crate::change_common::validate_change_sample_count(options.measure, options.n_samples)?;
        validate_distribution_change_query(query)?;
        let (baseline_data, comparison_data) = resolve_change_populations(data, query)?;
        Self::from_populations(graph_model, baseline_data, comparison_data, query, options)
    }

    fn from_populations(
        model: &'a CompiledCausalModel,
        baseline: TabularData,
        comparison: TabularData,
        query: &'a ChangeAttributionQuery,
        options: &'a DistributionChangeOptions,
    ) -> Result<Self, AttributionError> {
        let registry = MechanismRegistry::standard();
        let (_, baseline_assignments) =
            registry.assign_and_fit_kernel(model, &baseline, SelectionPolicy::BestScore)?;
        let (_, comparison_assignments) =
            registry.assign_and_fit_kernel(model, &comparison, SelectionPolicy::BestScore)?;
        Ok(Self {
            model,
            baseline,
            comparison,
            baseline_assignments,
            comparison_assignments,
            standard_normals: OnceLock::new(),
            query,
            options,
        })
    }

    /// Refit both populations and attribute the outcome using the draw's own row weights.
    /// # Errors
    /// Invalid weights, a refused refit or allocation, or cancellation.
    pub fn refit_row_weights(
        &self,
        baseline_weights: &[f64],
        comparison_weights: &[f64],
        ctx: &ExecutionContext,
    ) -> Result<ChangeAttributionResult, AttributionError> {
        self.refit_row_weights_inner(baseline_weights, comparison_weights, true, ctx)
    }

    fn refit_row_weights_inner(
        &self,
        baseline_weights: &[f64],
        comparison_weights: &[f64],
        reuse_noise: bool,
        ctx: &ExecutionContext,
    ) -> Result<ChangeAttributionResult, AttributionError> {
        let registry = MechanismRegistry::standard();
        let baseline = registry.refit_weighted_kernel(
            self.model,
            &self.baseline,
            &self.baseline_assignments,
            baseline_weights,
        )?;
        let comparison = registry.refit_weighted_kernel(
            self.model,
            &self.comparison,
            &self.comparison_assignments,
            comparison_weights,
        )?;
        let standard_normals =
            reuse_noise.then(|| self.common_gaussian_noise(&baseline, &comparison, ctx)).flatten();
        distribution_change_with_mechanisms(
            self.model,
            baseline,
            comparison,
            self.query,
            self.options,
            standard_normals,
            ctx,
        )
    }

    /// Reuse the standard normals of the common-random-number stream. With only linear
    /// Gaussian slots, every hybrid consumes one normal per row in the same node order.
    fn common_gaussian_noise(
        &self,
        baseline: &CompiledMechanismStore,
        comparison: &CompiledMechanismStore,
        ctx: &ExecutionContext,
    ) -> Option<Arc<[f64]>> {
        const MAX_CACHED_NORMALS: usize = 1 << 16;
        let cells = self.model.n_nodes().checked_mul(self.options.n_samples)?;
        if cells > MAX_CACHED_NORMALS
            || self.model.parent_gathers.len() != self.model.n_nodes()
            || ctx.memory_limit_bytes().is_some()
            || ctx.parallelism.max_threads.get() != 1
            || ctx.progress.is_some()
            || !baseline
                .slots
                .iter()
                .chain(comparison.slots.iter())
                .all(|slot| matches!(slot, MechanismSlot::LinearGaussian { .. }))
        {
            return None;
        }
        let seed = ctx.rng.master_seed();
        let (cached_seed, normals) = self.standard_normals.get_or_init(|| {
            let mut rng = ctx.rng.stream_for(
                StreamDomain::Attribution,
                stream_tag(DISTRIBUTION_STREAM, self.options.seed),
            );
            let normals =
                (0..cells).map(|_| antecedent_kernels::standard_normal(&mut rng)).collect();
            (seed, normals)
        });
        (*cached_seed == seed).then(|| Arc::clone(normals))
    }

    /// Refit both populations and attribute the outcome using the draw's own counts.
    /// # Errors
    /// Invalid counts, a refused refit or allocation, or cancellation.
    pub fn refit(
        &self,
        baseline_counts: &[f64],
        comparison_counts: &[f64],
        ctx: &ExecutionContext,
    ) -> Result<ChangeAttributionResult, AttributionError> {
        self.refit_frequency_inner(baseline_counts, comparison_counts, true, ctx)
    }

    fn refit_frequency_inner(
        &self,
        baseline_counts: &[f64],
        comparison_counts: &[f64],
        reuse_noise: bool,
        ctx: &ExecutionContext,
    ) -> Result<ChangeAttributionResult, AttributionError> {
        check_frequency_lengths(
            &self.baseline,
            &self.comparison,
            baseline_counts,
            comparison_counts,
        )?;
        let registry = MechanismRegistry::standard();
        let cancelled = || ctx.cancellation.is_cancelled();
        let baseline = registry.refit_frequency_weighted_polled_kernel(
            self.model,
            &self.baseline,
            &self.baseline_assignments,
            baseline_counts,
            &cancelled,
        )?;
        let comparison = registry.refit_frequency_weighted_polled_kernel(
            self.model,
            &self.comparison,
            &self.comparison_assignments,
            comparison_counts,
            &cancelled,
        )?;
        let standard_normals =
            reuse_noise.then(|| self.common_gaussian_noise(&baseline, &comparison, ctx)).flatten();
        distribution_change_with_mechanisms(
            self.model,
            baseline,
            comparison,
            self.query,
            self.options,
            standard_normals,
            ctx,
        )
    }
}

fn distribution_change_with_mechanisms(
    graph_model: &CompiledCausalModel,
    baseline_mechs: CompiledMechanismStore,
    comparison_mechs: CompiledMechanismStore,
    query: &ChangeAttributionQuery,
    options: &DistributionChangeOptions,
    standard_normals: Option<Arc<[f64]>>,
    ctx: &ExecutionContext,
) -> Result<ChangeAttributionResult, AttributionError> {
    let outcome_dense = resolve_outcome_dense(graph_model, query.outcome)?;

    let (players, player_kinds) =
        joint_players(graph_model, outcome_dense, query.max_components, query.components)?;
    if players.is_empty() {
        return Err(AttributionError::invalid_input("no components to attribute"));
    }
    crate::shapley::check_coalition_sample_budget(
        players.len(),
        &query.allocation,
        options.n_samples,
        ctx,
    )?;

    // Player → dense-node mapping hoisted out of the per-coalition path (was an
    // O(n_nodes) `dense_of` scan per player per coalition).
    let player_dense: Vec<Option<DenseNodeId>> =
        players.iter().map(|c| graph_model.dense_of(c.variable())).collect();
    // The hybrid model is built once at the all-baseline (mask 0) store and its slot array
    // is patched in place between masks; nothing is cloned per coalition.
    let hybrid = graph_model
        .clone()
        .with_mechanisms(CompiledMechanismStore { slots: Arc::clone(&baseline_mechs.slots) });

    let mut payoff = MechanismSwapPayoff {
        hybrid,
        baseline: baseline_mechs,
        comparison: comparison_mechs,
        player_kinds,
        player_dense,
        scratch: Coalition::empty(),
        outcome: outcome_dense,
        measure: options.measure,
        n_samples: options.n_samples,
        seed: options.seed,
        ctx,
        ws: MechanismWorkspace::default(),
        values_buf: Vec::new(),
        gaussian_draws: standard_normals.map(GaussianDraws::new),
        baseline_law: None,
        law_memo: crate::change_common::LawMemo::default(),
    };

    let v0 = payoff.value(&Coalition::empty())?;
    let full_mask = full_coalition_mask(players.len())?;
    let v_full = payoff.value(&full_mask)?;
    let total = total_change(options.measure, v0, v_full);

    let request = ChangeAllocation {
        outcome: query.outcome,
        players: &players,
        allocation: &query.allocation,
        model_for_paths: Some(graph_model),
    };
    run_change_allocation(&request, &mut payoff, total, Arc::from([]), ctx)
}

pub(crate) fn mechanism_players(
    model: &CompiledCausalModel,
    outcome: DenseNodeId,
    max_components: usize,
) -> Result<Vec<ComponentId>, AttributionError> {
    let (players, _) =
        joint_players(model, outcome, max_components, AttributionComponents::Mechanisms)?;
    Ok(players)
}

/// Why a node is a Shapley player in joint change attribution.
///
/// This records provenance, not behavior: on the [`distribution_change`] path every player
/// is realized the same way — a coalition bit swaps that node's fitted mechanism. For a root
/// the fitted mechanism *is* its marginal, so a mechanism swap already expresses an input
/// change; for a non-root, swapping the conditional is the only intervention that keeps the
/// causal factorization intact.
///
/// [`Input`](Self::Input) is currently unreachable here:
/// [`require_mechanism_or_joint`] rejects [`AttributionComponents::Inputs`] before
/// [`joint_players`] runs (that component set routes to `unit_change` instead), and
/// [`AttributionComponents::All`] is rejected too. Only `Mechanism` and `Both` occur.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PlayerKind {
    /// Node has a fitted mechanism and is an ancestor of the outcome.
    Mechanism,
    /// Outcome parent reached without a mechanism player. Unreachable on this path.
    Input,
    /// Outcome parent that is also a mechanism player.
    Both,
}

pub(crate) fn joint_players(
    model: &CompiledCausalModel,
    outcome: DenseNodeId,
    max_components: usize,
    components: AttributionComponents,
) -> Result<(Vec<ComponentId>, Vec<PlayerKind>), AttributionError> {
    let mut ws = GraphWorkspace::default();
    let mut anc = BitSet::default();
    model.graph.ancestors_of(&[outcome], &mut anc, &mut ws);

    let mut players = Vec::new();
    let mut kinds = Vec::new();

    if matches!(
        components,
        AttributionComponents::Mechanisms
            | AttributionComponents::InputsAndMechanisms
            | AttributionComponents::All
    ) {
        for gather in model.parent_gathers.iter() {
            let node = gather.child;
            if !anc.contains(node) {
                continue;
            }
            let var = model.output_layout.variables[node.as_usize()];
            players.push(ComponentId::from_variable(var));
            kinds.push(PlayerKind::Mechanism);
        }
    }

    if matches!(
        components,
        AttributionComponents::Inputs
            | AttributionComponents::InputsAndMechanisms
            | AttributionComponents::All
    ) && let Some(gather) = model.gather_for(outcome)
    {
        for &p in gather.parents.iter() {
            let var = model.output_layout.variables[p.as_usize()];
            let comp = ComponentId::from_variable(var);
            if let Some(idx) = players.iter().position(|&c| c == comp) {
                kinds[idx] = PlayerKind::Both;
            } else {
                players.push(comp);
                kinds.push(PlayerKind::Input);
            }
        }
    }

    if players.len() > max_components {
        return Err(AttributionError::SizeLimit {
            kind: "components",
            requested: players.len(),
            max: max_components,
        });
    }
    Ok((players, kinds))
}

/// Scratch for replaying the standard normals of a purely linear Gaussian hybrid.
struct GaussianDraws {
    standard_normals: Arc<[f64]>,
    parents: Vec<f64>,
    noise: Vec<f64>,
}

impl GaussianDraws {
    fn new(standard_normals: Arc<[f64]>) -> Self {
        Self { standard_normals, parents: Vec::new(), noise: Vec::new() }
    }

    fn evaluate(
        &mut self,
        model: &CompiledCausalModel,
        n_rows: usize,
        values: &mut Vec<f64>,
        ws: &mut MechanismWorkspace,
    ) -> Result<(), AttributionError> {
        values.resize(self.standard_normals.len(), 0.0);
        self.noise.resize(n_rows, 0.0);
        for (gather, normals) in
            model.parent_gathers.iter().zip(self.standard_normals.chunks_exact(n_rows))
        {
            let slot = model.mechanisms.get(gather.child);
            let MechanismSlot::LinearGaussian { sigma, .. } = slot else {
                return Err(AttributionError::unsupported("expected a linear Gaussian hybrid"));
            };
            self.parents.resize(gather.n_parents() * n_rows, 0.0);
            gather.gather(values, n_rows, &mut self.parents);
            let parents =
                ParentBatch { n_rows, n_parents: gather.n_parents(), values: &self.parents };
            for (noise, normal) in self.noise.iter_mut().zip(normals) {
                *noise = *sigma * *normal;
            }
            let start = gather.child.as_usize() * n_rows;
            antecedent_model::mechanism::evaluate_column(
                slot,
                parents,
                &self.noise,
                &mut values[start..start + n_rows],
                ws,
            )?;
        }
        Ok(())
    }
}

struct MechanismSwapPayoff<'a> {
    /// Hybrid model whose slots reflect `scratch`: baseline slots everywhere except
    /// comparison slots for set mechanism-player bits.
    hybrid: CompiledCausalModel,
    baseline: CompiledMechanismStore,
    comparison: CompiledMechanismStore,
    player_kinds: Vec<PlayerKind>,
    /// Dense node per player, hoisted at construction.
    player_dense: Vec<Option<DenseNodeId>>,
    /// Coalition currently applied to `hybrid`.
    scratch: Coalition,
    outcome: DenseNodeId,
    measure: DifferenceMeasure,
    n_samples: usize,
    seed: u64,
    ctx: &'a ExecutionContext,
    ws: MechanismWorkspace,
    /// Reused ancestral-sample buffer (`n_samples × n_nodes`).
    values_buf: Vec<f64>,
    gaussian_draws: Option<GaussianDraws>,
    /// Cached `(μ₀, σ₀²)` of the all-baseline outcome law for KL payoffs.
    baseline_law: Option<(f64, f64)>,
    /// Outcome laws computed so far, by coalition.
    law_memo: crate::change_common::LawMemo,
}

impl crate::change_common::CachedOutcomeLawPayoff for MechanismSwapPayoff<'_> {
    fn law_memo(&mut self) -> &mut crate::change_common::LawMemo {
        &mut self.law_memo
    }

    fn measure(&self) -> DifferenceMeasure {
        self.measure
    }

    fn baseline_law(&self) -> Option<(f64, f64)> {
        self.baseline_law
    }

    fn set_baseline_law(&mut self, law: (f64, f64)) {
        self.baseline_law = Some(law);
    }

    fn law_at(&mut self, coalition: &Coalition) -> Result<(f64, f64), AttributionError> {
        self.sample_outcome_law(coalition)
    }
}

impl CoalitionPayoff for MechanismSwapPayoff<'_> {
    fn value(&mut self, coalition: &Coalition) -> Result<f64, AttributionError> {
        crate::change_common::CachedOutcomeLawPayoff::cached_payoff_value(self, coalition)
    }

    fn fork<'a>(&'a self) -> Option<Box<dyn CoalitionPayoff + Send + 'a>> {
        Some(Box::new(MechanismSwapPayoff {
            hybrid: self.hybrid.clone(),
            baseline: self.baseline.clone(),
            comparison: self.comparison.clone(),
            player_kinds: self.player_kinds.clone(),
            player_dense: self.player_dense.clone(),
            scratch: self.scratch.clone(),
            outcome: self.outcome,
            measure: self.measure,
            n_samples: self.n_samples,
            seed: self.seed,
            ctx: self.ctx,
            ws: MechanismWorkspace::default(),
            values_buf: Vec::new(),
            gaussian_draws: self
                .gaussian_draws
                .as_ref()
                .map(|draws| GaussianDraws::new(Arc::clone(&draws.standard_normals))),
            baseline_law: self.baseline_law,
            law_memo: crate::change_common::LawMemo::default(),
        }))
    }
}

impl MechanismSwapPayoff<'_> {
    /// Outcome law under the hybrid model selected by `coalition`.
    ///
    /// A coalition bit means "use this player's comparison-fitted mechanism"; everything
    /// else stays at baseline. That mechanism swap is the *only* lever, and deliberately so.
    ///
    /// This previously also hard-set every `Input`/`Both` player to its column mean via
    /// `Intervention::set`, which `sample_with_overlay` realizes as `out.fill(v)` before
    /// mechanism sampling, then `continue`s. Two consequences, both wrong: the swapped
    /// mechanism for a `Both` player was never read (dead code), and the player's whole
    /// distribution collapsed to a point mass, so a regime difference that preserved the
    /// mean — a variance shift, a shape change — produced identical coalition values and was
    /// attributed exactly zero.
    fn sample_outcome_law(
        &mut self,
        coalition: &Coalition,
    ) -> Result<(f64, f64), AttributionError> {
        // Patch the hybrid's slot array incrementally: only bits that changed since the
        // previous mask are touched (restore to baseline on clear, swap in the comparison
        // slot on set). `Input`-kind players never swap slots; the resulting store is
        // value-identical to rebuilding the full hybrid from baseline for every coalition.
        let changed = coalition.symmetric_difference(&self.scratch);
        if !changed.is_empty() {
            let slots = unique_slots(&mut self.hybrid.mechanisms.slots);
            for i in changed {
                if matches!(self.player_kinds[i], PlayerKind::Input) {
                    continue;
                }
                let Some(d) = self.player_dense[i] else { continue };
                let idx = d.as_usize();
                let src = if coalition.contains(i) { &self.comparison } else { &self.baseline };
                slots[idx] = src.slots[idx].clone();
            }
            self.scratch = coalition.clone();
        }
        if let Some(draws) = &mut self.gaussian_draws {
            draws.evaluate(&self.hybrid, self.n_samples, &mut self.values_buf, &mut self.ws)?;
            let start = self.outcome.as_usize() * self.n_samples;
            return Ok(antecedent_stats::mean_var(&self.values_buf[start..start + self.n_samples]));
        }
        sample_outcome_law(
            &self.hybrid,
            self.outcome,
            self.n_samples,
            stream_tag(DISTRIBUTION_STREAM, self.seed),
            self.ctx,
            &mut self.ws,
            &mut self.values_buf,
        )
    }
}

/// Mutable view of a slot array this payoff owns exclusively (the hybrid model is never
/// shared); falls back to a private copy if it ever is.
fn unique_slots(slots: &mut Arc<[MechanismSlot]>) -> &mut [MechanismSlot] {
    if Arc::get_mut(slots).is_none() {
        *slots = Arc::from(slots.to_vec());
    }
    Arc::get_mut(slots).expect("slot array is uniquely owned")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::change_common::measure_value;
    use antecedent_core::{
        AllocationMethod, AttributionComponents, CachePolicy, CausalSchemaBuilder, MeasurementSpec,
        PopulationSelector, RoleHint, ShapleyConfig, SmallRoleSet, ValueType,
    };
    use antecedent_data::column::{Float64Column, ValidityBitmap};
    use antecedent_data::{OwnedColumn, OwnedColumnarStorage};
    use antecedent_graph::{Dag, DenseNodeId};
    use antecedent_model::{MechanismRegistry, SelectionPolicy};
    use serde::Deserialize;

    fn two_period_chain() -> (CompiledCausalModel, TabularData) {
        // X → Y; baseline Y = X; comparison Y = X + 5 (mechanism change on Y only).
        let n = 80usize;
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
        b.add_variable(
            "y",
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::OutcomeCandidate),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
        let schema = b.build().unwrap();
        let mut xv = Vec::with_capacity(n);
        let mut yv = Vec::with_capacity(n);
        for i in 0..n {
            let x = (i % 40) as f64 * 0.1;
            xv.push(x);
            if i < 40 {
                yv.push(1.0 + 2.0 * x);
            } else {
                yv.push(6.0 + 2.0 * x); // +5 intercept shift
            }
        }
        let validity = ValidityBitmap::all_valid(n);
        let cols = vec![
            OwnedColumn::Float64(
                Float64Column::new(VariableId::from_raw(0), Arc::from(xv), validity.clone())
                    .unwrap(),
            ),
            OwnedColumn::Float64(
                Float64Column::new(VariableId::from_raw(1), Arc::from(yv), validity).unwrap(),
            ),
        ];
        let data =
            TabularData::new(OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap());
        let mut g = Dag::with_variables(2);
        g.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        let model = CompiledCausalModel::compile(g).unwrap();
        (model, data)
    }

    /// [`two_period_chain`] with Y perturbed by a small deterministic per-row residual.
    ///
    /// `two_period_chain`'s `Y = a + 2X` is exactly noiseless, so every row bootstrap of it
    /// refits the identical OLS line regardless of which rows are repeated: a fit-uncertainty
    /// interval over such resamples is a point, not because refitting doesn't work, but because
    /// there is no sampling variation in a deterministic fixture to reveal. Adding a residual
    /// gives different bootstrap draws different multisets of residuals and hence different
    /// fitted intercepts.
    fn two_period_chain_with_noise() -> (CompiledCausalModel, TabularData) {
        let n = 80usize;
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
        b.add_variable(
            "y",
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::OutcomeCandidate),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
        let schema = b.build().unwrap();
        let mut xv = Vec::with_capacity(n);
        let mut yv = Vec::with_capacity(n);
        for i in 0..n {
            let x = (i % 40) as f64 * 0.1;
            xv.push(x);
            let base = if i < 40 { 1.0 + 2.0 * x } else { 6.0 + 2.0 * x };
            // Deterministic pseudo-noise (no RNG dependency): a few incommensurate frequencies
            // summed so no small subset of rows shares a residual. Real enough that a row
            // bootstrap's different multiset of residuals refits a genuinely different line.
            let t = i as f64;
            let noise =
                0.15 * (t * 0.913_1).sin() + 0.1 * (t * 2.071_3).sin() + 0.05 * (t * 5.311_7).sin();
            yv.push(base + noise);
        }
        let validity = ValidityBitmap::all_valid(n);
        let cols = vec![
            OwnedColumn::Float64(
                Float64Column::new(VariableId::from_raw(0), Arc::from(xv), validity.clone())
                    .unwrap(),
            ),
            OwnedColumn::Float64(
                Float64Column::new(VariableId::from_raw(1), Arc::from(yv), validity).unwrap(),
            ),
        ];
        let data =
            TabularData::new(OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap());
        let mut g = Dag::with_variables(2);
        g.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        let model = CompiledCausalModel::compile(g).unwrap();
        (model, data)
    }

    #[test]
    fn prepared_weighted_refits_match_each_fresh_change_allocation() {
        let (model, data) = two_period_chain_with_noise();
        let query = ChangeAttributionQuery::new(
            VariableId::from_raw(1),
            PopulationSelector::TimeRange { start: 0, end: 40 },
            PopulationSelector::TimeRange { start: 40, end: 80 },
        )
        .with_allocation(AllocationMethod::Shapley { approximation: ShapleyConfig::exact() });
        let options = DistributionChangeOptions {
            measure: DifferenceMeasure::MeanDiff,
            n_samples: 40,
            seed: 3,
        };
        let ctx = ExecutionContext::for_tests(1);
        let prepared = PreparedChangeRefit::new(&model, &data, &query, &options).unwrap();
        for frequency_weights in [true, false] {
            for seed in 0..4 {
                let weights = |offset| {
                    (0..40)
                        .map(|row| {
                            let weight = f64::from((row * 3 + seed + offset) % 7);
                            if frequency_weights { weight } else { (weight + 1.0) / 4.0 }
                        })
                        .collect::<Vec<_>>()
                };
                let baseline = weights(0);
                let comparison = weights(2);
                let run_fresh = if frequency_weights {
                    distribution_change_with_frequency_weights
                } else {
                    distribution_change_with_row_weights
                };
                let fresh = antecedent_core::execution_attempt::observe_execution(|| {
                    run_fresh(&model, &data, &query, &options, &baseline, &comparison, &ctx)
                });
                let reused = antecedent_core::execution_attempt::observe_execution(|| {
                    if frequency_weights {
                        prepared.refit(&baseline, &comparison, &ctx)
                    } else {
                        prepared.refit_row_weights(&baseline, &comparison, &ctx)
                    }
                });
                if frequency_weights {
                    assert_eq!(prepared.standard_normals.get().unwrap().1.len(), 80);
                }
                let solve = antecedent_core::execution_attempt::Operation::LeastSquaresSolve;
                assert!(
                    reused.report.counts(solve).completed < fresh.report.counts(solve).completed
                );
                let fresh = fresh.result.unwrap();
                let reused = reused.result.unwrap();
                assert_eq!(format!("{fresh:?}"), format!("{reused:?}"));
                assert_eq!(fresh.total_change.to_bits(), reused.total_change.to_bits());
                assert!(
                    fresh
                        .contributions
                        .iter()
                        .zip(reused.contributions.iter())
                        .all(|(a, b)| a.contribution.to_bits() == b.contribution.to_bits())
                );
            }
        }
        assert_eq!(prepared.standard_normals.get().unwrap().1.len(), 80);

        let other_ctx = ExecutionContext::for_tests(2);
        let weights = [1.0; 40];
        let fresh = distribution_change_with_row_weights(
            &model, &data, &query, &options, &weights, &weights, &other_ctx,
        )
        .unwrap();
        let reused = prepared.refit_row_weights(&weights, &weights, &other_ctx).unwrap();
        assert_eq!(format!("{fresh:?}"), format!("{reused:?}"));

        let fresh = distribution_change_with_frequency_weights(
            &model, &data, &query, &options, &weights, &weights, &other_ctx,
        )
        .unwrap();
        let reused = prepared.refit(&weights, &weights, &other_ctx).unwrap();
        assert_eq!(format!("{fresh:?}"), format!("{reused:?}"));
    }

    #[test]
    fn sampled_distribution_counts_follow_the_measure() {
        let (model, data) = two_period_chain_with_noise();
        let query = ChangeAttributionQuery::new(
            VariableId::from_raw(1),
            PopulationSelector::TimeRange { start: 0, end: 40 },
            PopulationSelector::TimeRange { start: 40, end: 80 },
        )
        .with_allocation(AllocationMethod::Shapley { approximation: ShapleyConfig::exact() });
        let ctx = ExecutionContext::for_tests(1);
        let opts = |measure, n_samples| DistributionChangeOptions { measure, n_samples, seed: 3 };
        for measure in [
            DifferenceMeasure::MeanDiff,
            DifferenceMeasure::VarianceDiff,
            DifferenceMeasure::GaussianKl,
        ] {
            assert!(matches!(
                distribution_change(&model, &data, &query, &opts(measure, 0), &ctx),
                Err(AttributionError::InvalidInput { .. })
            ));
            assert!(matches!(
                crate::latent_blocks::distribution_change_blocks(
                    &model,
                    &data,
                    &query,
                    &opts(measure, 0),
                    &[],
                    None,
                    &ctx
                ),
                Err(AttributionError::InvalidInput { .. })
            ));
        }
        assert!(
            distribution_change(&model, &data, &query, &opts(DifferenceMeasure::MeanDiff, 1), &ctx)
                .is_ok()
        );
        for measure in [DifferenceMeasure::VarianceDiff, DifferenceMeasure::GaussianKl] {
            assert!(matches!(
                distribution_change(&model, &data, &query, &opts(measure, 1), &ctx),
                Err(AttributionError::InvalidInput { .. })
            ));
        }
        assert!(
            distribution_change(
                &model,
                &data,
                &query,
                &opts(DifferenceMeasure::VarianceDiff, 2),
                &ctx
            )
            .is_ok()
        );
    }

    /// The row bootstrap reports estimation uncertainty the permutation-sampling standard error
    /// cannot: exact Shapley has none of the latter (`stderr` is `None`), yet refitting on
    /// resampled 40-row populations moves the contributions.
    #[allow(
        clippy::float_cmp,
        reason = "exact constants: the values compared are representable results, not measurements"
    )]
    #[test]
    fn fit_uncertainty_is_a_row_bootstrap_of_the_refit_attribution() {
        let (model, data) = two_period_chain_with_noise();
        let query = ChangeAttributionQuery::new(
            VariableId::from_raw(1),
            PopulationSelector::TimeRange { start: 0, end: 40 },
            PopulationSelector::TimeRange { start: 40, end: 80 },
        )
        .with_allocation(AllocationMethod::Shapley { approximation: ShapleyConfig::exact() });
        let opts = DistributionChangeOptions {
            measure: DifferenceMeasure::MeanDiff,
            n_samples: 400,
            seed: 3,
        };
        let serial = ExecutionContext::for_tests(1);
        let plain = distribution_change(&model, &data, &query, &opts, &serial).unwrap();
        assert!(plain.fit_uncertainty.is_none());
        assert!(plain.contributions.iter().all(|c| c.stderr.is_none()));

        let with_fit = distribution_change_with_fit_uncertainty(
            &model, &data, &query, &opts, 40, 0.9, &serial,
        )
        .unwrap();
        // The point attribution is the ordinary one.
        assert_eq!(with_fit.total_change, plain.total_change);
        assert_eq!(with_fit.contributions.len(), plain.contributions.len());
        let fit = with_fit.fit_uncertainty.as_ref().unwrap();
        assert_eq!((fit.replicates, fit.failures), (40, 0));
        assert!((fit.level - 0.9).abs() < 1e-15);
        let (lower, upper) = (fit.lower.as_ref().unwrap(), fit.upper.as_ref().unwrap());
        assert_eq!((lower.len(), upper.len()), (with_fit.contributions.len(), lower.len()));
        for j in 0..lower.len() {
            assert!(lower[j] <= upper[j]);
        }
        // Refitting on resamples moves the y contribution: a genuine interval, not a point.
        let y_idx = with_fit
            .contributions
            .iter()
            .position(|c| c.component.variable() == VariableId::from_raw(1))
            .unwrap();
        assert!(upper[y_idx] - lower[y_idx] > 1e-6);
        let (t_lo, t_hi) = fit.total_interval.unwrap();
        assert!(t_lo <= with_fit.total_change && with_fit.total_change <= t_hi);

        // Independent of the thread budget.
        let threaded = ExecutionContext::production(1, 4);
        let again = distribution_change_with_fit_uncertainty(
            &model, &data, &query, &opts, 40, 0.9, &threaded,
        )
        .unwrap();
        assert_eq!(again.fit_uncertainty, with_fit.fit_uncertainty);

        for (replicates, level) in [(1, 0.9), (10, 0.0), (10, 1.0)] {
            assert!(
                distribution_change_with_fit_uncertainty(
                    &model, &data, &query, &opts, replicates, level, &serial
                )
                .is_err()
            );
        }
    }

    #[test]
    fn attributes_mechanism_shift_to_y() {
        #[derive(Deserialize)]
        struct Fixture {
            cases: Vec<Case>,
            comparison: Comparison,
        }
        #[derive(Deserialize)]
        struct Case {
            id: String,
            total_change: f64,
            component_contributions: std::collections::BTreeMap<String, f64>,
        }
        #[derive(Deserialize)]
        struct Comparison {
            sampled_absolute_tolerance: f64,
        }
        let fixture: Fixture = serde_json::from_str(include_str!(
            "../../../assurance/verification/conformance/attribution/distribution_change_grid/expected.json"
        ))
        .unwrap();
        let expected =
            fixture.cases.iter().find(|case| case.id == "y_intercept_plus_five").unwrap();
        let (model, data) = two_period_chain();
        let query = ChangeAttributionQuery::new(
            VariableId::from_raw(1),
            PopulationSelector::TimeRange { start: 0, end: 40 },
            PopulationSelector::TimeRange { start: 40, end: 80 },
        )
        .with_allocation(AllocationMethod::Shapley { approximation: ShapleyConfig::exact() });
        let mut ctx = ExecutionContext::for_tests(1);
        ctx.cache_policy = CachePolicy::enabled(Some(1_000_000));
        let opts = DistributionChangeOptions {
            measure: DifferenceMeasure::MeanDiff,
            n_samples: 400,
            seed: 3,
        };
        let result = distribution_change(&model, &data, &query, &opts, &ctx).unwrap();
        assert!(
            (result.total_change - expected.total_change).abs()
                <= fixture.comparison.sampled_absolute_tolerance,
            "total={} expected={}",
            result.total_change,
            expected.total_change
        );
        let y_contrib = result
            .contributions
            .iter()
            .find(|c| c.component.variable() == VariableId::from_raw(1))
            .expect("y component");
        let x_contrib = result
            .contributions
            .iter()
            .find(|c| c.component.variable() == VariableId::from_raw(0))
            .map_or(0.0, |c| c.contribution);
        assert!(
            y_contrib.contribution.abs() > x_contrib.abs(),
            "y={} x={} all={:?}",
            y_contrib.contribution,
            x_contrib,
            result.contributions
        );
        // The fixture's exact mechanism-Shapley values: the whole shift belongs to y, none to x.
        let tolerance = fixture.comparison.sampled_absolute_tolerance;
        assert!(
            (y_contrib.contribution - expected.component_contributions["y"]).abs() <= tolerance,
            "y contribution {} vs fixture {}",
            y_contrib.contribution,
            expected.component_contributions["y"]
        );
        assert!(
            (x_contrib - expected.component_contributions["x"]).abs() <= tolerance,
            "x contribution {x_contrib} vs fixture {}",
            expected.component_contributions["x"]
        );
        // Exact Shapley efficiency is an algebraic identity of the cached telescoping sum
        // (every coalition value is deterministic under CRN), so no Monte Carlo slack.
        let phi_sum: f64 = result.contributions.iter().map(|c| c.contribution).sum();
        assert!(
            (phi_sum - result.total_change).abs() < 1e-9,
            "efficiency: Σφ={phi_sum} total={}",
            result.total_change
        );
    }

    #[test]
    fn exact_shapley_efficiency_sum_phi_equals_total_change() {
        let (model, data) = two_period_chain();
        let query = ChangeAttributionQuery::new(
            VariableId::from_raw(1),
            PopulationSelector::TimeRange { start: 0, end: 40 },
            PopulationSelector::TimeRange { start: 40, end: 80 },
        )
        .with_allocation(AllocationMethod::Shapley { approximation: ShapleyConfig::exact() });
        let mut ctx = ExecutionContext::for_tests(1);
        ctx.cache_policy = CachePolicy::enabled(Some(1_000_000));
        let opts = DistributionChangeOptions {
            measure: DifferenceMeasure::MeanDiff,
            n_samples: 800,
            seed: 11,
        };
        let result = distribution_change(&model, &data, &query, &opts, &ctx).unwrap();
        let phi_sum: f64 = result.contributions.iter().map(|c| c.contribution).sum();
        assert!(
            (phi_sum - result.total_change).abs() < 1e-9,
            "Σφ={phi_sum} total_change={}",
            result.total_change
        );
        assert!(result.total_change.is_finite() && result.total_change.abs() > 1.0);
    }

    /// `DifferenceMeasure::GaussianKl` end to end: exact-Shapley efficiency
    /// (`Σφ == v(N) − v(∅) == total_change`) holds for the KL payoff exactly as it
    /// does for `MeanDiff` — this is an algebraic identity of the coalition-cached
    /// Shapley telescoping sum, independent of the (nonlinear) payoff shape.
    #[test]
    fn gaussian_kl_efficiency_holds_end_to_end() {
        let (model, data) = two_period_chain();
        let query = ChangeAttributionQuery::new(
            VariableId::from_raw(1),
            PopulationSelector::TimeRange { start: 0, end: 40 },
            PopulationSelector::TimeRange { start: 40, end: 80 },
        )
        .with_allocation(AllocationMethod::Shapley { approximation: ShapleyConfig::exact() });
        let mut ctx = ExecutionContext::for_tests(1);
        ctx.cache_policy = CachePolicy::enabled(Some(1_000_000));
        let opts = DistributionChangeOptions {
            measure: DifferenceMeasure::GaussianKl,
            n_samples: 800,
            seed: 13,
        };
        let result = distribution_change(&model, &data, &query, &opts, &ctx).unwrap();
        let phi_sum: f64 = result.contributions.iter().map(|c| c.contribution).sum();
        assert!(
            (phi_sum - result.total_change).abs() < 1e-6,
            "Σφ={phi_sum} total_change={}",
            result.total_change
        );
        // Gaussian KL >= 0 always; the +5 intercept shift on Y must register as a
        // genuine, nonzero divergence for this test to be meaningful.
        assert!(
            result.total_change.is_finite() && result.total_change > 0.0,
            "total_change={}",
            result.total_change
        );
    }

    /// `DifferenceMeasure::GaussianKl` payoff value, pinned against a hand-computed
    /// closed-form Gaussian KL (not just checked for internal self-consistency).
    /// `measure_value` is exactly the computation `MechanismSwapPayoff::value`
    /// delegates to for the `GaussianKl` branch, so this pins the actual payoff
    /// arithmetic that was previously untested.
    #[test]
    fn measure_value_gaussian_kl_matches_closed_form() {
        // KL(N(2,3) ‖ N(0,1)) = 0.5 * (ln(1/3) + (3 + (2-0)^2)/1 - 1)
        let expected = 0.5_f64 * ((1.0_f64 / 3.0).ln() + 7.0 - 1.0);
        let got = measure_value(
            DifferenceMeasure::GaussianKl,
            &Coalition::from_bits(1),
            2.0,
            3.0,
            Some((0.0, 1.0)),
        )
        .unwrap();
        assert!((got - expected).abs() < 1e-12, "got={got} expected={expected}");

        // The all-baseline coalition (mask == 0) is defined as exactly zero
        // divergence, regardless of the sampled (mu, var) passed in — matching
        // `v(∅) == 0` used by the efficiency identity above.
        let empty = measure_value(
            DifferenceMeasure::GaussianKl,
            &Coalition::empty(),
            2.0,
            3.0,
            Some((0.0, 1.0)),
        )
        .unwrap();
        assert!(empty.abs() < f64::EPSILON, "expected exact 0.0, got {empty}");

        // Missing cached baseline law with a non-empty mask is a hard error, not a
        // silent 0.0 — the payoff must have cached v(∅) first.
        assert!(
            measure_value(DifferenceMeasure::GaussianKl, &Coalition::from_bits(1), 2.0, 3.0, None)
                .is_err()
        );
    }

    #[test]
    fn inputs_and_mechanisms_runs() {
        let (model, data) = two_period_chain();
        let query = ChangeAttributionQuery::new(
            VariableId::from_raw(1),
            PopulationSelector::TimeRange { start: 0, end: 40 },
            PopulationSelector::TimeRange { start: 40, end: 80 },
        )
        .with_components(AttributionComponents::InputsAndMechanisms)
        .with_allocation(AllocationMethod::Shapley { approximation: ShapleyConfig::exact() });
        let ctx = ExecutionContext::for_tests(1);
        let opts = DistributionChangeOptions {
            measure: DifferenceMeasure::MeanDiff,
            n_samples: 200,
            seed: 5,
        };
        let result = distribution_change(&model, &data, &query, &opts, &ctx).unwrap();
        // Truth by construction: Y's intercept moves by exactly +5 while X's law is the same
        // 40 values in both periods, so the whole +5 is Y's mechanism and X contributes 0.
        assert!((result.total_change - 5.0).abs() < 1e-3, "total={}", result.total_change);
        let phi = |raw: u32| {
            result
                .contributions
                .iter()
                .find(|c| c.component.variable() == VariableId::from_raw(raw))
                .map_or(0.0, |c| c.contribution)
        };
        assert!((phi(1) - 5.0).abs() < 1e-3, "y={}", phi(1));
        assert!(phi(0).abs() < 1e-3, "x={}", phi(0));
    }

    #[test]
    fn path_based_allocation_fills_breakdown() {
        let (model, data) = two_period_chain();
        let (store, _) = MechanismRegistry::standard()
            .assign_and_fit_kernel(&model, &data, SelectionPolicy::BestScore)
            .unwrap();
        let model = model.with_mechanisms(store);
        let query = ChangeAttributionQuery::new(
            VariableId::from_raw(1),
            PopulationSelector::TimeRange { start: 0, end: 40 },
            PopulationSelector::TimeRange { start: 40, end: 80 },
        )
        .with_allocation(AllocationMethod::PathBased);
        let ctx = ExecutionContext::for_tests(1);
        let opts = DistributionChangeOptions {
            measure: DifferenceMeasure::MeanDiff,
            n_samples: 200,
            seed: 7,
        };
        let result = distribution_change(&model, &data, &query, &opts, &ctx).unwrap();
        assert!(!result.path_breakdown.is_empty(), "path_breakdown should be populated");
        // Truth by construction: the +5 intercept shift on Y is the whole change.
        assert!((result.total_change - 5.0).abs() < 1e-3, "total={}", result.total_change);
        // The breakdown only apportions each player's share across its paths: it must sum
        // to the players' total.
        let by_path: f64 = result.path_breakdown.iter().map(|p| p.contribution).sum();
        assert!((by_path - result.contribution_sum()).abs() < 1e-9, "paths={by_path}");
    }

    /// Adversarial fixture: X's law is identical between populations (same 40
    /// values repeated); only Y's intercept moves by +5. The true change
    /// decomposition is X = 0, Y = `total_change` — X's mechanism never moved, so
    /// swapping it between baseline and comparison cannot move the outcome law.
    /// `PathBased` must not attribute a share of the change to X merely because
    /// X→Y has a nonzero path coefficient in the (pooled) model used for
    /// structure.
    #[test]
    fn path_based_attributes_only_the_mechanism_that_changed() {
        let (model, data) = two_period_chain();
        let (store, _) = MechanismRegistry::standard()
            .assign_and_fit_kernel(&model, &data, SelectionPolicy::BestScore)
            .unwrap();
        let model = model.with_mechanisms(store);
        let query = ChangeAttributionQuery::new(
            VariableId::from_raw(1),
            PopulationSelector::TimeRange { start: 0, end: 40 },
            PopulationSelector::TimeRange { start: 40, end: 80 },
        )
        .with_allocation(AllocationMethod::PathBased);
        let ctx = ExecutionContext::for_tests(1);
        let opts = DistributionChangeOptions {
            measure: DifferenceMeasure::MeanDiff,
            n_samples: 400,
            seed: 7,
        };
        let result = distribution_change(&model, &data, &query, &opts, &ctx).unwrap();
        let x_contrib = result
            .contributions
            .iter()
            .find(|c| c.component.variable() == VariableId::from_raw(0))
            .map_or(0.0, |c| c.contribution);
        let y_contrib = result
            .contributions
            .iter()
            .find(|c| c.component.variable() == VariableId::from_raw(1))
            .expect("y component")
            .contribution;
        assert!(
            x_contrib.abs() < 0.25,
            "X's mechanism did not change; expected ~0, got x={x_contrib} y={y_contrib} \
             total={}",
            result.total_change
        );
        assert!(
            (y_contrib - result.total_change).abs() < 0.25,
            "all of the change is Y's; expected y≈total, got x={x_contrib} y={y_contrib} \
             total={}",
            result.total_change
        );
        // Efficiency: shares still sum exactly to the measured total change.
        let sum: f64 = result.contributions.iter().map(|c| c.contribution).sum();
        assert!(
            (sum - result.total_change).abs() < 1e-6,
            "sum={sum} total={}",
            result.total_change
        );
    }

    #[test]
    fn weighted_refit_attribution_matches_independent_change_and_efficiency() {
        let (model, data) = two_period_chain_with_noise();
        let query = ChangeAttributionQuery::new(
            VariableId::from_raw(1),
            PopulationSelector::TimeRange { start: 0, end: 40 },
            PopulationSelector::TimeRange { start: 40, end: 80 },
        );
        let weights = vec![1.0; 40];
        let result = distribution_change_with_row_weights(
            &model,
            &data,
            &query,
            &DistributionChangeOptions {
                measure: DifferenceMeasure::MeanDiff,
                n_samples: 100,
                seed: 9,
            },
            &weights,
            &weights,
            &ExecutionContext::for_tests(9),
        )
        .unwrap();
        let sum: f64 = result.contributions.iter().map(|c| c.contribution).sum();
        // Independent fixture truth: Y shifts by +5 while X's population is unchanged.
        assert!((result.total_change - 5.0).abs() < 0.3, "{}", result.total_change);
        assert!((sum - result.total_change).abs() < 1e-8);
    }

    /// Four mechanism players, so the coalition schedule is wide enough to be evaluated
    /// on worker threads: the attribution is bit-identical at every thread count.
    #[test]
    fn mechanism_swap_attribution_does_not_depend_on_thread_count() {
        let n = 120usize;
        let mut b = CausalSchemaBuilder::new();
        for name in ["x0", "x1", "x2", "y"] {
            b.add_variable(
                name,
                ValueType::Continuous,
                SmallRoleSet::from_hint(if name == "y" {
                    RoleHint::OutcomeCandidate
                } else {
                    RoleHint::Context
                }),
                None,
                None,
                MeasurementSpec::default(),
            )
            .unwrap();
        }
        let schema = b.build().unwrap();
        let mut columns: Vec<Vec<f64>> = (0..4).map(|_| Vec::with_capacity(n)).collect();
        for i in 0..n {
            let shifted = if i < n / 2 { 0.0 } else { 1.0 };
            let wobble = |k: f64| ((i as f64 + 1.0) * k).sin();
            let x0 = wobble(0.37) + 0.1 * (i % 7) as f64;
            let x1 = (0.8 + 0.5 * shifted) * x0 + 0.3 * wobble(1.1) + shifted;
            let x2 = 0.6 * x1 - 0.4 * x0 + 0.2 * wobble(2.3) + 0.5 * shifted;
            let y = (1.2 + shifted) * x2 + 0.5 * x1 + 0.25 * wobble(3.7) + 2.0 * shifted;
            for (column, value) in columns.iter_mut().zip([x0, x1, x2, y]) {
                column.push(value);
            }
        }
        let validity = ValidityBitmap::all_valid(n);
        let cols = columns
            .into_iter()
            .enumerate()
            .map(|(k, values)| {
                OwnedColumn::Float64(
                    Float64Column::new(
                        VariableId::from_raw(k as u32),
                        Arc::from(values),
                        validity.clone(),
                    )
                    .unwrap(),
                )
            })
            .collect::<Vec<_>>();
        let data =
            TabularData::new(OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap());
        let mut g = Dag::with_variables(4);
        for (from, to) in [(0, 1), (0, 2), (1, 2), (2, 3), (1, 3)] {
            g.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
        }
        let model = CompiledCausalModel::compile(g).unwrap();
        let attribute = |approximation: ShapleyConfig, measure: DifferenceMeasure, threads: u32| {
            let query = ChangeAttributionQuery::new(
                VariableId::from_raw(3),
                PopulationSelector::TimeRange { start: 0, end: 60 },
                PopulationSelector::TimeRange { start: 60, end: 120 },
            )
            .with_allocation(AllocationMethod::Shapley { approximation });
            let mut ctx = ExecutionContext::for_tests(21);
            ctx.parallelism = antecedent_core::Parallelism::bounded(
                antecedent_core::NonZeroThreadCount::new(threads).unwrap(),
            );
            ctx.cache_policy = CachePolicy::enabled(Some(1_000_000));
            let options = DistributionChangeOptions { measure, n_samples: 300, seed: 5 };
            let result = distribution_change(&model, &data, &query, &options, &ctx).unwrap();
            let values: Vec<u64> =
                result.contributions.iter().map(|c| c.contribution.to_bits()).collect();
            (values, result.total_change.to_bits(), result.budget.evaluations)
        };
        for approximation in [ShapleyConfig::exact(), ShapleyConfig::monte_carlo(30).with_seed(3)] {
            for measure in [DifferenceMeasure::MeanDiff, DifferenceMeasure::GaussianKl] {
                let serial = attribute(approximation, measure, 1);
                assert_eq!(serial.0.len(), 4, "four mechanism players");
                for threads in [2u32, 4] {
                    assert_eq!(
                        attribute(approximation, measure, threads),
                        serial,
                        "{approximation:?} {measure:?} threads={threads}"
                    );
                }
            }
        }
    }
}
