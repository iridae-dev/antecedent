//! Structure-change attribution via dual-graph parent-set Shapley.
//!
//! Given baseline and comparison DAGs over the same variables, attributes the
//! change in the outcome marginal to nodes whose parent sets differ. Hybrid
//! graphs swap comparison parent sets for coalition members; mechanisms are
//! re-fit under each hybrid (population-owned data for the parent-set owner).
//!
//! A *structure player* is therefore "the node's parent set **and** its mechanism refit on
//! the comparison population": parameter drift on parents the node kept is reported as that
//! node's contribution. Nodes whose parent sets agree are never players and keep their
//! baseline fit, so [`ChangeAttributionResult::total_change`] is the change explained by
//! the players; the change measured directly on the two populations is reported separately
//! as [`ChangeAttributionResult::observed_change`], with
//! [`ChangeAttributionResult::unexplained_change`] as the remainder.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::HashMap;
use std::sync::Arc;

#[cfg(test)]
use antecedent_core::AllocationMethod;
#[cfg(test)]
use antecedent_core::AttributionComponents;
#[cfg(test)]
use antecedent_core::ShapleyConfig;
#[cfg(test)]
use antecedent_core::VariableId;
use antecedent_core::{ChangeAttributionQuery, ComponentId, ExecutionContext};
use antecedent_data::{TableView, TabularData};
use antecedent_graph::{BitSet, Dag, DenseNodeId, GraphWorkspace};
use antecedent_model::{
    CompiledCausalModel, CompiledMechanismStore, MechanismRegistry, MechanismSlot,
    MechanismWorkspace, SelectionPolicy,
};

use crate::change_common::{
    ChangeAllocation, ChangeOptions, STRUCTURE_STREAM, observed_change, run_change_allocation,
    sample_outcome_law, stream_tag, total_change,
};
use crate::coalition::{Coalition, full_coalition_mask};
use crate::distribution_change::DifferenceMeasure;
use crate::error::AttributionError;
use crate::prep::{
    require_structure_components, resolve_change_populations, resolve_outcome_dense,
};
use crate::result::ChangeAttributionResult;
use crate::shapley::CoalitionPayoff;

/// Compiled and hybrid models retained per structure-change payoff.
///
/// Exact Shapley revisits masks; past this many distinct masks the payoff
/// recompiles instead of growing without a bound. Recompilation is the same graph.
const STRUCTURE_CACHE_CAP: usize = 64;

/// Options for structure-change attribution.
#[derive(Clone, Debug)]
pub struct StructureChangeOptions {
    /// Difference measure on the outcome samples.
    pub measure: DifferenceMeasure,
    /// Draws per coalition: at least one for means, two for variance or Gaussian KL.
    pub n_samples: usize,
    /// RNG seed for sampling.
    pub seed: u64,
}

impl Default for StructureChangeOptions {
    fn default() -> Self {
        let o = ChangeOptions::default_mean();
        Self { measure: o.measure, n_samples: o.n_samples, seed: o.seed }
    }
}

/// Attribute outcome-marginal change to differing parent sets between two graphs.
///
/// `baseline_model` and `comparison_model` must share the same variable layout.
/// Only nodes whose parent sets differ and that are ancestors of the outcome
/// (in either graph) are Shapley players; other structural diffs are reported
/// in [`ChangeAttributionResult::unidentified`]. A player swaps both its parent set and
/// its comparison-fitted mechanism. [`ChangeAttributionResult::total_change`] is the change
/// those players explain; [`ChangeAttributionResult::observed_change`] is the change measured
/// on the two populations, so any change outside the players shows up as
/// [`ChangeAttributionResult::unexplained_change`].
///
/// # Errors
///
/// Layout mismatch, empty players, cyclic hybrids, fit/sample failures, or
/// Shapley size limits.
pub fn structure_change(
    baseline_model: &CompiledCausalModel,
    comparison_model: &CompiledCausalModel,
    data: &TabularData,
    query: &ChangeAttributionQuery,
    options: &StructureChangeOptions,
    ctx: &ExecutionContext,
) -> Result<ChangeAttributionResult, AttributionError> {
    structure_change_impl(baseline_model, comparison_model, data, query, options, None, ctx)
}

/// [`structure_change`] with both populations' mechanisms refit under `refit`, the families of
/// each hybrid held at the ones selected on the unweighted populations: one replicate of the
/// row bootstrap (counts) or one draw of the posterior over the mechanisms (row weights).
///
/// # Errors
///
/// As [`structure_change`], and weights that do not match the resolved populations.
pub fn structure_change_with_refit(
    baseline_model: &CompiledCausalModel,
    comparison_model: &CompiledCausalModel,
    data: &TabularData,
    query: &ChangeAttributionQuery,
    options: &StructureChangeOptions,
    refit: &crate::distribution_change::PopulationRefit<'_>,
    ctx: &ExecutionContext,
) -> Result<ChangeAttributionResult, AttributionError> {
    structure_change_impl(baseline_model, comparison_model, data, query, options, Some(refit), ctx)
}

/// Row weights of a refit: baseline, comparison, and whether they are counts.
type RefitWeights = (Vec<f64>, Vec<f64>, bool);

fn structure_change_impl(
    baseline_model: &CompiledCausalModel,
    comparison_model: &CompiledCausalModel,
    data: &TabularData,
    query: &ChangeAttributionQuery,
    options: &StructureChangeOptions,
    refit: Option<&crate::distribution_change::PopulationRefit<'_>>,
    ctx: &ExecutionContext,
) -> Result<ChangeAttributionResult, AttributionError> {
    crate::change_common::validate_change_sample_count(options.measure, options.n_samples)?;
    query.validate()?;
    require_structure_components(
        query.components,
        "structure_change requires AttributionComponents::Structure",
    )?;
    validate_shared_layout(baseline_model, comparison_model)?;

    let (baseline_data, comparison_data) = resolve_change_populations(data, query)?;
    if let Some(refit) = refit
        && (refit.baseline().len() != baseline_data.row_count()
            || refit.comparison().len() != comparison_data.row_count())
    {
        return Err(AttributionError::invalid_input(
            "attribution refit weights must match resolved population sizes",
        ));
    }
    let outcome_dense = resolve_outcome_dense(baseline_model, query.outcome)?;
    // Outcome must resolve in both layouts (already same VariableIds).
    let _ = resolve_outcome_dense(comparison_model, query.outcome)?;

    let (players, unidentified) =
        structure_players(baseline_model, comparison_model, outcome_dense, query.max_components)?;
    if players.is_empty() {
        return Err(AttributionError::invalid_input(
            "no structure components to attribute (parent sets agree on outcome ancestors)",
        ));
    }
    crate::shapley::check_coalition_sample_budget(
        players.len(),
        &query.allocation,
        options.n_samples,
        ctx,
    )?;

    // Player → dense-node mapping hoisted out of the per-coalition path (this is
    // invariant across coalitions; it was previously recomputed per mask).
    let variables = &baseline_model.output_layout.variables;
    let mut player_nodes = Vec::with_capacity(players.len());
    for c in &players {
        let Some(idx) = variables.iter().position(|v| *v == c.variable()) else {
            return Err(AttributionError::missing_var("structure player", c.variable()));
        };
        #[allow(
            clippy::cast_possible_truncation,
            reason = "idx is a position within the model output layout, whose node ids are u32 by construction"
        )]
        player_nodes.push(DenseNodeId::from_raw(idx as u32));
    }
    let mut player_of_node: Vec<Option<usize>> = vec![None; baseline_model.n_nodes()];
    for (pi, node) in player_nodes.iter().enumerate() {
        player_of_node[node.as_usize()] = Some(pi);
    }

    // The change actually present in the data, independent of which nodes are players.
    let observed = observed_change(
        options.measure,
        &baseline_data.float64_values(query.outcome)?,
        &comparison_data.float64_values(query.outcome)?,
    )?;

    let mut payoff = StructureSwapPayoff {
        baseline_graph: Arc::clone(&baseline_model.graph),
        comparison_graph: Arc::clone(&comparison_model.graph),
        baseline_data,
        comparison_data,
        players: players.clone(),
        player_nodes,
        player_of_node,
        outcome: outcome_dense,
        measure: options.measure,
        n_samples: options.n_samples,
        seed: options.seed,
        ctx,
        ws: MechanismWorkspace::default(),
        values_buf: Vec::new(),
        baseline_law: None,
        law_memo: crate::change_common::LawMemo::default(),
        fits: None,
        refit: refit.map(|r| (r.baseline().to_vec(), r.comparison().to_vec(), r.is_counts())),
        compiled_cache: HashMap::new(),
        hybrid_cache: HashMap::new(),
    };

    let v0 = payoff.value(&Coalition::empty())?;
    let full_mask = full_coalition_mask(players.len())?;
    let v_full = payoff.value(&full_mask)?;
    let total = total_change(options.measure, v0, v_full);

    let request = ChangeAllocation {
        outcome: query.outcome,
        players: &players,
        allocation: &query.allocation,
        model_for_paths: Some(baseline_model),
    };
    let mut result =
        run_change_allocation(&request, &mut payoff, total, Arc::from(unidentified), ctx)?;
    result.observed_change = Some(observed);
    Ok(result)
}

fn validate_shared_layout(
    baseline: &CompiledCausalModel,
    comparison: &CompiledCausalModel,
) -> Result<(), AttributionError> {
    if baseline.n_nodes() != comparison.n_nodes() {
        return Err(AttributionError::invalid_input(
            "baseline and comparison models must have the same node count",
        ));
    }
    if baseline.output_layout.variables.as_ref() != comparison.output_layout.variables.as_ref() {
        return Err(AttributionError::invalid_input(
            "baseline and comparison models must share the same VariableId layout",
        ));
    }
    Ok(())
}

fn sorted_parents(graph: &Dag, node: DenseNodeId) -> Vec<DenseNodeId> {
    let mut p = graph.parents(node).to_vec();
    p.sort_by_key(|id| id.raw());
    p
}

fn parent_sets_differ(baseline: &Dag, comparison: &Dag, node: DenseNodeId) -> bool {
    sorted_parents(baseline, node) != sorted_parents(comparison, node)
}

/// Players = differing parent sets among outcome ancestors (either graph).
/// Non-ancestor structural diffs → `unidentified`.
fn structure_players(
    baseline: &CompiledCausalModel,
    comparison: &CompiledCausalModel,
    outcome: DenseNodeId,
    max_components: usize,
) -> Result<(Vec<ComponentId>, Vec<ComponentId>), AttributionError> {
    let mut ws = GraphWorkspace::default();
    let mut anc_base = BitSet::default();
    let mut anc_cmp = BitSet::default();
    baseline.graph.ancestors_of(&[outcome], &mut anc_base, &mut ws);
    comparison.graph.ancestors_of(&[outcome], &mut anc_cmp, &mut ws);

    let n = baseline.n_nodes();
    let mut players = Vec::new();
    let mut unidentified = Vec::new();
    for i in 0..n {
        #[allow(
            clippy::cast_possible_truncation,
            reason = "the graphs' node count is bounded by DenseNodeId, which is u32 by construction"
        )]
        let node = DenseNodeId::from_raw(i as u32);
        if !parent_sets_differ(&baseline.graph, &comparison.graph, node) {
            continue;
        }
        let var = baseline.output_layout.variables[i];
        let comp = ComponentId::from_variable(var);
        let relevant = anc_base.contains(node) || anc_cmp.contains(node);
        if relevant {
            players.push(comp);
        } else {
            unidentified.push(comp);
        }
    }
    if players.len() > max_components {
        return Err(AttributionError::SizeLimit {
            kind: "components",
            requested: players.len(),
            max: max_components,
        });
    }
    Ok((players, unidentified))
}

/// Build a hybrid DAG: comparison parents for the players in `coalition`, else baseline.
#[allow(
    clippy::needless_range_loop,
    reason = "index-based loop over parallel arrays; the subscript also names the matrix coordinate"
)]
pub(crate) fn hybrid_structure_dag(
    baseline: &Dag,
    comparison: &Dag,
    player_nodes: &[DenseNodeId],
    coalition: &Coalition,
) -> Result<Dag, AttributionError> {
    let n = baseline.node_count();
    if comparison.node_count() != n {
        return Err(AttributionError::invalid_input(
            "baseline and comparison graphs must have the same node count",
        ));
    }
    let n_u32 = u32::try_from(n).map_err(|_| AttributionError::invalid_input("too many nodes"))?;
    let mut g = Dag::with_variables(n_u32);
    // Player index by node, so choosing each node's parent source is O(1).
    let mut player_of_node: Vec<Option<usize>> = vec![None; n];
    for (pi, p) in player_nodes.iter().enumerate() {
        player_of_node[p.as_usize()] = Some(pi);
    }
    for i in 0..n {
        #[allow(
            clippy::cast_possible_truncation,
            reason = "n was checked to fit u32 above (n_u32)"
        )]
        let child = DenseNodeId::from_raw(i as u32);
        let use_comparison = player_of_node[i].is_some_and(|pi| coalition.contains(pi));
        let parents =
            if use_comparison { comparison.parents(child) } else { baseline.parents(child) };
        for &p in parents {
            g.insert_directed(p, child).map_err(|e| match e {
                antecedent_graph::GraphError::Cycle { .. } => AttributionError::unsupported(
                    "hybrid structure for this coalition is cyclic; structure contribution undefined",
                ),
                other => AttributionError::Graph(other),
            })?;
        }
    }
    Ok(g)
}

/// Mechanism stores backing every coalition's hybrid model.
///
/// Only *player* nodes' parent sets vary across coalition masks; every other node
/// keeps its baseline parent set in every hybrid. A node's mechanism fit depends
/// only on `(node, parent set, population)` — `MechanismRegistry::assign_and_fit`
/// fits each node independently from its own column and its parents' columns via
/// deterministic solvers (no RNG anywhere in the fit paths, and the compiled model
/// is consulted only for the shared variable layout, which is identical across
/// hybrids). So there are exactly two distinct fits per node, not two full-model
/// refits per coalition:
///
/// * `baseline`: fit on the baseline population under the all-baseline hybrid
///   (mask 0) — supplies every non-player node and every unset player bit.
/// * `comparison`: fit on the comparison population under the full-coalition
///   hybrid — supplies each set player bit (its comparison parent set).
///
/// Hybrid parent *order* is also invariant: `hybrid_structure_dag` inserts each
/// node's parents by iterating the source graph's parent slice, so the gather-plan
/// parent order (and hence coefficient alignment) for a node is identical in every
/// hybrid that gives it the same parent-set source. Composing per-mask stores from
/// these two fits is therefore numerically identical to the previous per-coalition
/// double refit (pinned by `memoized_fits_match_per_coalition_refit`).
#[derive(Clone)]
struct StructureFits {
    baseline: CompiledMechanismStore,
    comparison: CompiledMechanismStore,
}

struct StructureSwapPayoff<'a> {
    baseline_graph: Arc<Dag>,
    comparison_graph: Arc<Dag>,
    baseline_data: TabularData,
    comparison_data: TabularData,
    players: Vec<ComponentId>,
    /// Dense node per player (aligned with `players`), hoisted at construction.
    player_nodes: Vec<DenseNodeId>,
    /// Player index of each dense node (`None` for non-players).
    player_of_node: Vec<Option<usize>>,
    outcome: DenseNodeId,
    measure: DifferenceMeasure,
    n_samples: usize,
    seed: u64,
    ctx: &'a ExecutionContext,
    ws: MechanismWorkspace,
    /// Reused ancestral-sample buffer (`n_samples × n_nodes`).
    values_buf: Vec<f64>,
    baseline_law: Option<(f64, f64)>,
    /// Outcome laws computed so far, by coalition.
    law_memo: crate::change_common::LawMemo,
    /// Memoized mechanism fits (two `assign_and_fit` calls total; see [`StructureFits`]).
    fits: Option<StructureFits>,
    /// Row weights the two fits are made under, when the fits are one replicate of a
    /// resampling rather than the point fits.
    refit: Option<RefitWeights>,
    /// Memoized compiled hybrid graphs keyed by coalition.
    ///
    /// Capped so a wide exact allocation cannot retain every hybrid. A miss
    /// recompiles the same graph.
    compiled_cache: HashMap<Coalition, CompiledCausalModel>,
    /// Memoized full hybrid models (graph + composed mechanisms) keyed by coalition,
    /// so a repeated coalition samples straight from the cached model without cloning it.
    hybrid_cache: HashMap<Coalition, CompiledCausalModel>,
}

impl crate::change_common::CachedOutcomeLawPayoff for StructureSwapPayoff<'_> {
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

impl CoalitionPayoff for StructureSwapPayoff<'_> {
    fn value(&mut self, coalition: &Coalition) -> Result<f64, AttributionError> {
        crate::change_common::CachedOutcomeLawPayoff::cached_payoff_value(self, coalition)
    }

    fn fork<'a>(&'a self) -> Option<Box<dyn CoalitionPayoff + Send + 'a>> {
        Some(Box::new(StructureSwapPayoff {
            baseline_graph: Arc::clone(&self.baseline_graph),
            comparison_graph: Arc::clone(&self.comparison_graph),
            baseline_data: self.baseline_data.clone(),
            comparison_data: self.comparison_data.clone(),
            players: self.players.clone(),
            player_nodes: self.player_nodes.clone(),
            player_of_node: self.player_of_node.clone(),
            outcome: self.outcome,
            measure: self.measure,
            n_samples: self.n_samples,
            seed: self.seed,
            ctx: self.ctx,
            ws: MechanismWorkspace::default(),
            values_buf: Vec::new(),
            baseline_law: self.baseline_law,
            law_memo: crate::change_common::LawMemo::default(),
            fits: self.fits.clone(),
            refit: self.refit.clone(),
            compiled_cache: self.compiled_cache.clone(),
            hybrid_cache: self.hybrid_cache.clone(),
        }))
    }
}

impl StructureSwapPayoff<'_> {
    /// Compile (or fetch the memoized) hybrid graph for `coalition`.
    ///
    /// Cyclic hybrids are not cached: the error is re-raised on every request,
    /// exactly as the previous per-coalition compile did.
    fn compiled_for(
        &mut self,
        coalition: &Coalition,
    ) -> Result<CompiledCausalModel, AttributionError> {
        if let Some(compiled) = self.compiled_cache.get(coalition) {
            return Ok(compiled.clone());
        }
        let hybrid = hybrid_structure_dag(
            &self.baseline_graph,
            &self.comparison_graph,
            &self.player_nodes,
            coalition,
        )?;
        let compiled = CompiledCausalModel::compile(hybrid)?;
        if self.compiled_cache.len() < STRUCTURE_CACHE_CAP {
            self.compiled_cache.insert(coalition.clone(), compiled.clone());
        }
        Ok(compiled)
    }

    /// Fit the two memoized stores on first use (see [`StructureFits`]).
    ///
    /// This compiles the full-coalition hybrid up front, so a cyclic full
    /// coalition now errors on the first payoff evaluation instead of at
    /// `v_full`; both evaluations happen back-to-back inside `structure_change`
    /// before any allocation, so the public result is the same error. Likewise a
    /// fit failure on the comparison population surfaces under the full-coalition
    /// hybrid structure rather than per mask — previously each mask also fit the
    /// comparison population (mostly discarding the result), so failures could
    /// surface under structures whose fits were never used.
    fn ensure_fits(&mut self) -> Result<(), AttributionError> {
        if self.fits.is_some() {
            return Ok(());
        }
        let full_mask = full_coalition_mask(self.players.len())?;
        let compiled_baseline = self.compiled_for(&Coalition::empty())?;
        let compiled_full = self.compiled_for(&full_mask)?;
        let (mut baseline, baseline_assignments) = MechanismRegistry::standard()
            .assign_and_fit_kernel(
                &compiled_baseline,
                &self.baseline_data,
                SelectionPolicy::BestScore,
            )?;
        let (mut comparison, comparison_assignments) = MechanismRegistry::standard()
            .assign_and_fit_kernel(
                &compiled_full,
                &self.comparison_data,
                SelectionPolicy::BestScore,
            )?;
        if let Some((baseline_weights, comparison_weights, counts)) = &self.refit {
            baseline = crate::distribution_change::refit_under_weights(
                &compiled_baseline,
                &self.baseline_data,
                &baseline_assignments,
                baseline_weights,
                *counts,
                self.ctx,
            )?;
            comparison = crate::distribution_change::refit_under_weights(
                &compiled_full,
                &self.comparison_data,
                &comparison_assignments,
                comparison_weights,
                *counts,
                self.ctx,
            )?;
        }
        self.fits = Some(StructureFits { baseline, comparison });
        Ok(())
    }

    /// Hybrid model for `coalition`: the compiled hybrid graph with comparison-fitted slots for
    /// the coalition's players and baseline-fitted slots everywhere else. This matches the old
    /// `hybrid_mechanisms(base_store, cmp_store, ..)` output exactly (see the
    /// [`StructureFits`] docs for why the per-node fits agree). Built once per coalition.
    fn build_hybrid(
        &mut self,
        coalition: &Coalition,
    ) -> Result<CompiledCausalModel, AttributionError> {
        self.ensure_fits()?;
        let compiled = self.compiled_for(coalition)?;
        let Some(fits) = self.fits.as_ref() else {
            return Err(AttributionError::invalid_input(
                "structure-change hybrid was built before its mechanism fits",
            ));
        };
        let slots: Vec<MechanismSlot> = (0..compiled.n_nodes())
            .map(|i| {
                let use_comparison =
                    self.player_of_node[i].is_some_and(|pi| coalition.contains(pi));
                let store = if use_comparison { &fits.comparison } else { &fits.baseline };
                store.slots[i].clone()
            })
            .collect();
        Ok(compiled.with_mechanisms(CompiledMechanismStore { slots: Arc::from(slots) }))
    }

    fn sample_outcome_law(
        &mut self,
        coalition: &Coalition,
    ) -> Result<(f64, f64), AttributionError> {
        let model = if let Some(cached) = self.hybrid_cache.get(coalition) {
            cached
        } else {
            let built = self.build_hybrid(coalition)?;
            if self.hybrid_cache.len() >= STRUCTURE_CACHE_CAP {
                return sample_outcome_law(
                    &built,
                    self.outcome,
                    self.n_samples,
                    stream_tag(STRUCTURE_STREAM, self.seed),
                    self.ctx,
                    &mut self.ws,
                    &mut self.values_buf,
                );
            }
            self.hybrid_cache.entry(coalition.clone()).or_insert(built)
        };
        sample_outcome_law(
            model,
            self.outcome,
            self.n_samples,
            stream_tag(STRUCTURE_STREAM, self.seed),
            self.ctx,
            &mut self.ws,
            &mut self.values_buf,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use antecedent_core::{
        CachePolicy, CausalSchemaBuilder, MeasurementSpec, PopulationSelector, RoleHint,
        SmallRoleSet, StreamDomain, ValueType,
    };
    use antecedent_data::column::{Float64Column, ValidityBitmap};
    use antecedent_data::{OwnedColumn, OwnedColumnarStorage};
    use antecedent_graph::DenseNodeId;
    use antecedent_model::sample_observational;
    use antecedent_stats::mean_var;
    use serde::Deserialize;

    /// Baseline X→Y vs comparison Z→Y; Y intercept/slope differ across periods.
    fn parent_swap_fixture() -> (CompiledCausalModel, CompiledCausalModel, TabularData) {
        parent_swap_fixture_with_z_shift(0.0)
    }

    /// As [`parent_swap_fixture`], with Z's *own* law shifted by `z_shift` in the comparison
    /// period. Z is a root in both graphs, so its shift is not a structure change.
    fn parent_swap_fixture_with_z_shift(
        z_shift: f64,
    ) -> (CompiledCausalModel, CompiledCausalModel, TabularData) {
        let n = 80usize;
        let mut b = CausalSchemaBuilder::new();
        for (name, role) in
            [("x", RoleHint::Context), ("z", RoleHint::Context), ("y", RoleHint::OutcomeCandidate)]
        {
            b.add_variable(
                name,
                ValueType::Continuous,
                SmallRoleSet::from_hint(role),
                None,
                None,
                MeasurementSpec::default(),
            )
            .unwrap();
        }
        let schema = b.build().unwrap();
        let mut xv = Vec::with_capacity(n);
        let mut zv = Vec::with_capacity(n);
        let mut yv = Vec::with_capacity(n);
        for i in 0..n {
            let x = (i % 40) as f64 * 0.1;
            let z = ((i + 7) % 40) as f64 * 0.1 + if i < 40 { 0.0 } else { z_shift };
            xv.push(x);
            zv.push(z);
            if i < 40 {
                yv.push(1.0 + 2.0 * x);
            } else {
                yv.push(8.0 + 3.0 * z);
            }
        }
        let validity = ValidityBitmap::all_valid(n);
        let cols = vec![
            OwnedColumn::Float64(
                Float64Column::new(VariableId::from_raw(0), Arc::from(xv), validity.clone())
                    .unwrap(),
            ),
            OwnedColumn::Float64(
                Float64Column::new(VariableId::from_raw(1), Arc::from(zv), validity.clone())
                    .unwrap(),
            ),
            OwnedColumn::Float64(
                Float64Column::new(VariableId::from_raw(2), Arc::from(yv), validity).unwrap(),
            ),
        ];
        let data =
            TabularData::new(OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap());

        let mut g0 = Dag::with_variables(3);
        g0.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(2)).unwrap();
        let mut g1 = Dag::with_variables(3);
        g1.insert_directed(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
        let baseline = CompiledCausalModel::compile(g0).unwrap();
        let comparison = CompiledCausalModel::compile(g1).unwrap();
        (baseline, comparison, data)
    }

    #[test]
    fn sampled_structure_counts_follow_the_measure() {
        let (baseline, comparison, data) = parent_swap_fixture();
        let query = ChangeAttributionQuery::new(
            VariableId::from_raw(2),
            PopulationSelector::TimeRange { start: 0, end: 40 },
            PopulationSelector::TimeRange { start: 40, end: 80 },
        )
        .with_components(AttributionComponents::Structure)
        .with_allocation(AllocationMethod::Shapley { approximation: ShapleyConfig::exact() });
        let ctx = ExecutionContext::for_tests(1);
        let opts = |measure, n_samples| StructureChangeOptions { measure, n_samples, seed: 5 };
        for measure in [
            DifferenceMeasure::MeanDiff,
            DifferenceMeasure::VarianceDiff,
            DifferenceMeasure::GaussianKl,
        ] {
            assert!(matches!(
                structure_change(&baseline, &comparison, &data, &query, &opts(measure, 0), &ctx),
                Err(AttributionError::InvalidInput { .. })
            ));
        }
        assert!(
            structure_change(
                &baseline,
                &comparison,
                &data,
                &query,
                &opts(DifferenceMeasure::MeanDiff, 1),
                &ctx
            )
            .is_ok()
        );
        for measure in [DifferenceMeasure::VarianceDiff, DifferenceMeasure::GaussianKl] {
            assert!(matches!(
                structure_change(&baseline, &comparison, &data, &query, &opts(measure, 1), &ctx),
                Err(AttributionError::InvalidInput { .. })
            ));
        }
        assert!(
            structure_change(
                &baseline,
                &comparison,
                &data,
                &query,
                &opts(DifferenceMeasure::VarianceDiff, 2),
                &ctx
            )
            .is_ok()
        );
    }

    #[test]
    fn attributes_parent_set_change_to_y() {
        #[derive(Deserialize)]
        struct Fixture {
            cases: Vec<Case>,
            comparison: Comparison,
        }
        #[derive(Deserialize)]
        struct Case {
            id: String,
            #[serde(default)]
            changed_players: Vec<String>,
            #[serde(default)]
            unidentified: Vec<String>,
        }
        #[derive(Deserialize)]
        struct Comparison {
            absolute_tolerance: f64,
        }
        let fixture: Fixture = serde_json::from_str(include_str!(
            "../../../assurance/verification/conformance/attribution/structure_change_grid/expected.json"
        ))
        .unwrap();
        let expected = fixture.cases.iter().find(|case| case.id == "single_parent_swap").unwrap();
        let (baseline, comparison, data) = parent_swap_fixture();
        let query = ChangeAttributionQuery::new(
            VariableId::from_raw(2),
            PopulationSelector::TimeRange { start: 0, end: 40 },
            PopulationSelector::TimeRange { start: 40, end: 80 },
        )
        .with_components(AttributionComponents::Structure)
        .with_allocation(AllocationMethod::Shapley { approximation: ShapleyConfig::exact() });
        let mut ctx = ExecutionContext::for_tests(1);
        ctx.cache_policy = CachePolicy::enabled(Some(1_000_000));
        let opts = StructureChangeOptions {
            measure: DifferenceMeasure::MeanDiff,
            n_samples: 600,
            seed: 5,
        };
        let result = structure_change(&baseline, &comparison, &data, &query, &opts, &ctx).unwrap();
        assert!(result.total_change.abs() > 2.0, "total={}", result.total_change);
        let y = result
            .contributions
            .iter()
            .find(|c| c.component.variable() == VariableId::from_raw(2))
            .expect("y player");
        assert_eq!(result.contributions.len(), expected.changed_players.len());
        // One player, exact Shapley: φ_y = v({y}) − v(∅) = v(all) − v(∅) = total_change, the
        // same two deterministic coalition values, so no Monte Carlo slack applies.
        assert!(
            (y.contribution - result.total_change).abs() < fixture.comparison.absolute_tolerance,
            "y={} total={}",
            y.contribution,
            result.total_change
        );
        assert_eq!(result.unidentified.len(), expected.unidentified.len());
        // Every ancestor differing between periods is a player here, so the players' change
        // is (up to Monte Carlo) the observed change. Independent truth from the fixture:
        // both periods see every 0.1-grid value 0..3.9 once, so E[x] = E[z] = 1.95 and the
        // outcome means are 1 + 2·1.95 = 4.9 and 8 + 3·1.95 = 13.85.
        let observed = result.observed_change.expect("structure change measures the observed Δ");
        assert!((observed - (13.85 - 4.9)).abs() < 1e-9, "observed={observed}");
        let unexplained = result.unexplained_change().expect("unexplained");
        assert!((unexplained - (observed - result.contribution_sum())).abs() < 1e-12);
        assert!(unexplained.abs() < 1.0, "unexplained={unexplained}");
        // The single player's contribution is the closed-form counterfactual change: y under the
        // comparison mechanism 8 + 3 z versus the baseline mechanism 1 + 2 x, both over the
        // baseline law (E[x] = E[z] = 1.95), i.e. 13.85 - 4.9 = 8.95. The 600 Monte Carlo draws
        // of a quantity with SD about 3 * 1.15 leave a standard error near 0.14; the band is
        // four of them, so it excludes the mean-shift-free answer (0) and either mechanism's
        // slope error.
        assert!((y.contribution - 8.95).abs() < 0.6, "y={}", y.contribution);
        assert!((result.total_change - 8.95).abs() < 0.6, "total={}", result.total_change);
    }

    /// A shift in Z's own law is not a structure change, so no player carries it: the
    /// players' `total_change` stays ≈ 13.85 − 4.9 while the observed change is
    /// (8 + 3·11.95) − 4.9 = 38.95, leaving ≈ 30 = 3 · 10 unexplained instead of silently
    /// absent.
    #[test]
    fn change_outside_the_players_is_reported_as_unexplained() {
        let (baseline, comparison, data) = parent_swap_fixture_with_z_shift(10.0);
        let query = ChangeAttributionQuery::new(
            VariableId::from_raw(2),
            PopulationSelector::TimeRange { start: 0, end: 40 },
            PopulationSelector::TimeRange { start: 40, end: 80 },
        )
        .with_components(AttributionComponents::Structure)
        .with_allocation(AllocationMethod::Shapley { approximation: ShapleyConfig::exact() });
        let mut ctx = ExecutionContext::for_tests(1);
        ctx.cache_policy = CachePolicy::enabled(Some(1_000_000));
        let opts = StructureChangeOptions {
            measure: DifferenceMeasure::MeanDiff,
            n_samples: 2_000,
            seed: 5,
        };
        let result = structure_change(&baseline, &comparison, &data, &query, &opts, &ctx).unwrap();
        let observed = result.observed_change.expect("observed");
        assert!((observed - 38.95).abs() < 1e-9, "observed={observed}");
        assert!((result.total_change - 8.95).abs() < 1.0, "total={}", result.total_change);
        let unexplained = result.unexplained_change().expect("unexplained");
        assert!((unexplained - 30.0).abs() < 1.5, "unexplained={unexplained}");
    }

    /// Pins the memoization refactor: for every coalition mask, the payoff's
    /// memoized two-fit composition must reproduce, bit for bit, the previous
    /// implementation's per-coalition double refit (hybrid compile, baseline fit,
    /// comparison fit, slot mix, CRN sampling). No fit-call counter is reachable
    /// from this crate (`assign_and_fit` keeps no call statistics), so numeric
    /// equality against an inline reimplementation of the old path is the pinned
    /// evidence instead.
    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "one fixture exercised end to end; later assertions read locals built above them"
    )]
    fn memoized_fits_match_per_coalition_refit() {
        // Two players: baseline x→m, x→y vs comparison z→m, m→y.
        let n = 80usize;
        let mut b = CausalSchemaBuilder::new();
        for (name, role) in [
            ("x", RoleHint::Context),
            ("z", RoleHint::Context),
            ("m", RoleHint::Context),
            ("y", RoleHint::OutcomeCandidate),
        ] {
            b.add_variable(
                name,
                ValueType::Continuous,
                SmallRoleSet::from_hint(role),
                None,
                None,
                MeasurementSpec::default(),
            )
            .unwrap();
        }
        let schema = b.build().unwrap();
        let mut xv = Vec::with_capacity(n);
        let mut zv = Vec::with_capacity(n);
        let mut mv = Vec::with_capacity(n);
        let mut yv = Vec::with_capacity(n);
        for i in 0..n {
            let x = (i % 40) as f64 * 0.1;
            let z = ((i + 7) % 40) as f64 * 0.1;
            let m = if i < 40 { 0.5 + 1.5 * x } else { 2.0 + 0.8 * z };
            let y = if i < 40 { 1.0 + 2.0 * x } else { 3.0 + 1.2 * m };
            xv.push(x);
            zv.push(z);
            mv.push(m);
            yv.push(y);
        }
        let validity = ValidityBitmap::all_valid(n);
        let cols = vec![xv, zv, mv, yv]
            .into_iter()
            .enumerate()
            .map(|(vi, vals)| {
                OwnedColumn::Float64(
                    Float64Column::new(
                        VariableId::from_raw(vi as u32),
                        Arc::from(vals),
                        validity.clone(),
                    )
                    .unwrap(),
                )
            })
            .collect();
        let data =
            TabularData::new(OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap());

        let x = DenseNodeId::from_raw(0);
        let z = DenseNodeId::from_raw(1);
        let m = DenseNodeId::from_raw(2);
        let y = DenseNodeId::from_raw(3);
        let mut g0 = Dag::with_variables(4);
        g0.insert_directed(x, m).unwrap();
        g0.insert_directed(x, y).unwrap();
        let mut g1 = Dag::with_variables(4);
        g1.insert_directed(z, m).unwrap();
        g1.insert_directed(m, y).unwrap();
        let baseline = CompiledCausalModel::compile(g0).unwrap();
        let comparison = CompiledCausalModel::compile(g1).unwrap();

        let query = ChangeAttributionQuery::new(
            VariableId::from_raw(3),
            PopulationSelector::TimeRange { start: 0, end: 40 },
            PopulationSelector::TimeRange { start: 40, end: 80 },
        )
        .with_components(AttributionComponents::Structure);
        let ctx = ExecutionContext::for_tests(1);
        let (baseline_data, comparison_data) =
            crate::prep::resolve_change_populations(&data, &query).unwrap();

        let players = vec![
            ComponentId::from_variable(VariableId::from_raw(2)),
            ComponentId::from_variable(VariableId::from_raw(3)),
        ];
        let player_nodes = vec![m, y];
        let seed = 9u64;
        let n_samples = 300usize;

        let mut payoff = StructureSwapPayoff {
            baseline_graph: Arc::clone(&baseline.graph),
            comparison_graph: Arc::clone(&comparison.graph),
            baseline_data: baseline_data.clone(),
            comparison_data: comparison_data.clone(),
            players,
            player_nodes: player_nodes.clone(),
            player_of_node: vec![None, None, Some(0), Some(1)],
            outcome: y,
            measure: DifferenceMeasure::MeanDiff,
            n_samples,
            seed,
            ctx: &ctx,
            ws: MechanismWorkspace::default(),
            values_buf: Vec::new(),
            baseline_law: None,
            law_memo: crate::change_common::LawMemo::default(),
            fits: None,
            refit: None,
            compiled_cache: HashMap::new(),
            hybrid_cache: HashMap::new(),
        };

        for mask in 0..4u64 {
            let coalition = Coalition::from_bits(mask);
            // Reference: the pre-memoization per-coalition path, inlined.
            let hybrid =
                hybrid_structure_dag(&baseline.graph, &comparison.graph, &player_nodes, &coalition)
                    .unwrap();
            let compiled = CompiledCausalModel::compile(hybrid).unwrap();
            let (base_store, _) = MechanismRegistry::standard()
                .assign_and_fit_kernel(&compiled, &baseline_data, SelectionPolicy::BestScore)
                .unwrap();
            let (cmp_store, _) = MechanismRegistry::standard()
                .assign_and_fit_kernel(&compiled, &comparison_data, SelectionPolicy::BestScore)
                .unwrap();
            let mut slots = base_store.slots.to_vec();
            for (pi, &p) in player_nodes.iter().enumerate() {
                if coalition.contains(pi) {
                    slots[p.as_usize()] = cmp_store.slots[p.as_usize()].clone();
                }
            }
            let model =
                compiled.with_mechanisms(CompiledMechanismStore { slots: Arc::from(slots) });
            let mut rng =
                ctx.rng.stream_for(StreamDomain::Attribution, stream_tag(STRUCTURE_STREAM, seed));
            let mut ws = MechanismWorkspace::default();
            let batch = sample_observational(&model, n_samples, &mut rng, &mut ws, &ctx).unwrap();
            let (mu_ref, var_ref) = mean_var(batch.column(y.as_usize()).unwrap());
            let var_ref = var_ref.max(1e-12);

            let (mu, var) = payoff.sample_outcome_law(&coalition).unwrap();
            assert!(
                mu.to_bits() == mu_ref.to_bits() && var.to_bits() == var_ref.to_bits(),
                "mask={mask}: memoized ({mu}, {var}) != refit ({mu_ref}, {var_ref})"
            );
        }
    }

    #[test]
    fn rejects_mechanism_components() {
        let (baseline, comparison, data) = parent_swap_fixture();
        let query = ChangeAttributionQuery::new(
            VariableId::from_raw(2),
            PopulationSelector::TimeRange { start: 0, end: 40 },
            PopulationSelector::TimeRange { start: 40, end: 80 },
        )
        .with_components(AttributionComponents::Mechanisms);
        let ctx = ExecutionContext::for_tests(1);
        let err = structure_change(
            &baseline,
            &comparison,
            &data,
            &query,
            &StructureChangeOptions::default(),
            &ctx,
        )
        .unwrap_err();
        assert!(matches!(err, AttributionError::Unsupported { .. }));
    }

    #[test]
    fn non_ancestor_structural_diff_is_unidentified() {
        // Baseline: X→Y, W→V. Comparison: Z→Y, W→V removed (V root).
        // Outcome Y: only Y differs among ancestors; V is unidentified.
        let n = 60usize;
        let mut b = CausalSchemaBuilder::new();
        for name in ["x", "z", "y", "w", "v"] {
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
        let cols: Vec<_> = (0..5)
            .map(|vi| {
                let vals: Vec<f64> = (0..n).map(|i| (i + vi) as f64 * 0.05).collect();
                OwnedColumn::Float64(
                    Float64Column::new(
                        VariableId::from_raw(vi as u32),
                        Arc::from(vals),
                        ValidityBitmap::all_valid(n),
                    )
                    .unwrap(),
                )
            })
            .collect();
        // Overwrite y with structure-sensitive law.
        let mut yv = Vec::with_capacity(n);
        for i in 0..n {
            let x = (i % 30) as f64 * 0.1;
            let z = ((i + 3) % 30) as f64 * 0.1;
            yv.push(if i < 30 { 1.0 + 2.0 * x } else { 7.0 + 2.5 * z });
        }
        let mut cols = cols;
        cols[2] = OwnedColumn::Float64(
            Float64Column::new(
                VariableId::from_raw(2),
                Arc::from(yv),
                ValidityBitmap::all_valid(n),
            )
            .unwrap(),
        );
        let data =
            TabularData::new(OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap());

        let x = DenseNodeId::from_raw(0);
        let z = DenseNodeId::from_raw(1);
        let y = DenseNodeId::from_raw(2);
        let w = DenseNodeId::from_raw(3);
        let v = DenseNodeId::from_raw(4);

        let mut g0 = Dag::with_variables(5);
        g0.insert_directed(x, y).unwrap();
        g0.insert_directed(w, v).unwrap();
        let mut g1 = Dag::with_variables(5);
        g1.insert_directed(z, y).unwrap();
        // V is root in comparison (no W→V).

        let baseline = CompiledCausalModel::compile(g0).unwrap();
        let comparison = CompiledCausalModel::compile(g1).unwrap();
        let query = ChangeAttributionQuery::new(
            VariableId::from_raw(2),
            PopulationSelector::TimeRange { start: 0, end: 30 },
            PopulationSelector::TimeRange { start: 30, end: 60 },
        )
        .with_components(AttributionComponents::Structure)
        .with_allocation(AllocationMethod::Shapley { approximation: ShapleyConfig::exact() });
        let mut ctx = ExecutionContext::for_tests(1);
        ctx.cache_policy = CachePolicy::enabled(Some(1_000_000));
        let opts = StructureChangeOptions {
            measure: DifferenceMeasure::MeanDiff,
            n_samples: 400,
            seed: 1,
        };
        let result = structure_change(&baseline, &comparison, &data, &query, &opts, &ctx).unwrap();
        assert!(
            result.unidentified.iter().any(|c| c.variable() == VariableId::from_raw(4)),
            "v should be unidentified: {:?}",
            result.unidentified
        );
        assert!(
            result.contributions.iter().any(|c| c.component.variable() == VariableId::from_raw(2)),
            "y should be a player"
        );
    }
}
