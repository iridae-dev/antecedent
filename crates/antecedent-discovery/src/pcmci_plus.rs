//! PCMCI+ returning a temporal CPDAG.
//!
//! Implements Runge (2020) / pinned baseline `run_pcmciplus`:
//! 1. Lagged-only PC1 skeleton \(\widehat{\mathcal{B}}^-\).
//! 2. Contemporaneous MCI phase with conditioning on contemp neighbors plus lagged parents.
//! 3. Majority collider orientation (sepset subset re-tests) with out-of-band conflicts.
//! 4. Meek R1–R3 restricted to contemporaneous undirected links.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::HashMap;
use std::sync::Arc;

use antecedent_core::{ExecutionContext, Lag, VariableId};
use antecedent_data::{LaggedFrame, TimeSeriesData};
use antecedent_graph::{DenseNodeId, NodeRef, TemporalCpdagReview};
use antecedent_stats::FdrAdjustment;

use crate::combinations::Combinations;
use crate::constraints::{DiscoveryConstraints, KnowledgeScope};
use crate::engine::{
    CiMemo, CiProbe, DiscoveryWorkspace, LaggedSearch, PcmciEngine, ci_conditioning_capacity,
    mci_conditioning, parents_of_target, refuse_truncated_mci,
};
use crate::error::DiscoveryError;
use crate::evidence::{
    cpdag_evidence_from_oriented, cpdag_from_scored_links, symmetrize_contemporaneous_links,
    threshold_scored_links,
};
use crate::orientation::{
    ColliderLegState, ContempMeekR1, ContempMeekR2, ContempMeekR3, ContempMeekR4, OrientationRule,
    OrientationState, RuleDelta, classify_collider_leg, run_orientation_to_fixed_point,
    try_orient_undirected,
};
use crate::pcmci_family::pcmci_family_builders;
use crate::pipeline::{
    algorithm_record, lagged_node_index, orientation_state_from_sepsets, push_diagnostic,
    with_links_retained,
};
use crate::result::{
    CpdagDiscoveryResult, DiscoveryIteration, DiscoveryPerformanceRecord, LaggedLink, PcSepsets,
    ScoredLink, discovery_assumptions,
};

/// PCMCI+ discovery: contemporaneous + lagged links → oriented [`antecedent_graph::TemporalCpdag`].
#[derive(Clone, Debug)]
pub struct PcmciPlus {
    /// Shared engine (`min_lag` typically 0; crate-private — use builders / [`Self::engine`]).
    pub(crate) engine: PcmciEngine,
    /// Multiple-testing adjustment (`None` = off). Contemporaneous links are
    /// excluded from the family by default (pinned baseline).
    pub fdr: Option<FdrAdjustment>,
}

impl Default for PcmciPlus {
    fn default() -> Self {
        Self::new()
    }
}

impl PcmciPlus {
    /// Default PCMCI+ with `min_lag = 0`.
    #[must_use]
    pub fn new() -> Self {
        let mut constraints = DiscoveryConstraints::default();
        constraints.temporal.min_lag = Lag::CONTEMPORANEOUS;
        Self {
            engine: PcmciEngine::new().with_constraints(constraints),
            fdr: Some(FdrAdjustment::bh()),
        }
    }

    pcmci_family_builders!();

    /// Run PCMCI+ and return a CPDAG-backed discovery result.
    ///
    /// Evidence and review both carry the oriented [`antecedent_graph::TemporalCpdag`]
    ///; undirected contemporaneous marks are preserved.
    ///
    /// # Errors
    ///
    /// Engine / orientation failures.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled DiscoverTemporal route, which runs this kernel function with the same inputs"
    )]
    pub fn run(
        &self,
        data: &TimeSeriesData,
        variables: &[VariableId],
        workspace: &mut DiscoveryWorkspace,
        ctx: &ExecutionContext,
    ) -> Result<CpdagDiscoveryResult, DiscoveryError> {
        self.run_kernel(data, variables, workspace, ctx)
    }

    #[doc(hidden)]
    pub fn run_kernel(
        &self,
        data: &TimeSeriesData,
        variables: &[VariableId],
        workspace: &mut DiscoveryWorkspace,
        ctx: &ExecutionContext,
    ) -> Result<CpdagDiscoveryResult, DiscoveryError> {
        let frame = LaggedFrame::from_series(
            data,
            variables,
            self.engine.frame_depth()?,
            &ctx.kernel_policy,
        )
        .map_err(DiscoveryError::from)?;
        self.run_on_frame(&frame, variables, workspace, ctx)
    }

    /// Run PCMCI+ over the units of a panel: every unit's lag windows are built inside that
    /// unit and the rows are pooled ([`LaggedFrame::from_panel`]).
    ///
    /// # Errors
    ///
    /// Engine / orientation failures.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled DiscoverTemporal route, which runs this kernel function with the same inputs"
    )]
    pub fn run_panel(
        &self,
        units: &[TimeSeriesData],
        variables: &[VariableId],
        workspace: &mut DiscoveryWorkspace,
        ctx: &ExecutionContext,
    ) -> Result<CpdagDiscoveryResult, DiscoveryError> {
        self.run_panel_kernel(units, variables, workspace, ctx)
    }

    #[doc(hidden)]
    pub fn run_panel_kernel(
        &self,
        units: &[TimeSeriesData],
        variables: &[VariableId],
        workspace: &mut DiscoveryWorkspace,
        ctx: &ExecutionContext,
    ) -> Result<CpdagDiscoveryResult, DiscoveryError> {
        let frame = LaggedFrame::from_panel(
            units,
            variables,
            self.engine.frame_depth()?,
            &ctx.kernel_policy,
        )
        .map_err(DiscoveryError::from)?;
        self.run_on_frame(&frame, variables, workspace, ctx)
    }

    fn admit_frame(
        &self,
        frame: &LaggedFrame,
        variables: &[VariableId],
        ctx: &ExecutionContext,
    ) -> Result<(), DiscoveryError> {
        self.engine.constraints.validate_temporal_ci_options()?;
        self.engine
            .constraints
            .check_background_knowledge(KnowledgeScope::Lagged, variables)
            .map_err(DiscoveryError::Knowledge)?;
        let alpha = self.engine.constraints.alpha;
        crate::ci::ensure_ci_decisions_meaningful(
            &*self.engine.ci,
            self.engine.constraints.significance,
            frame.n_effective(),
            alpha,
            self.fdr.is_some(),
        )?;
        crate::ci::ensure_ci_fits_frame(&*self.engine.ci, frame)?;
        if let Some(hard) = ctx.memory_limit_bytes()
            && frame.values_bytes() > hard
        {
            return Err(DiscoveryError::Unsupported {
                message: "lagged frames exceed ExecutionContext memory hard limit",
            });
        }

        Ok(())
    }

    /// Run PCMCI+ on a pre-built (optionally row-filtered) lagged frame.
    ///
    /// # Errors
    ///
    /// Engine / orientation failures.
    #[allow(
        clippy::too_many_lines,
        reason = "one linear pass whose steps share local state; splitting it would thread the same locals through helpers"
    )]
    #[doc(hidden)]
    pub fn run_on_frame(
        &self,
        frame: &LaggedFrame,
        variables: &[VariableId],
        workspace: &mut DiscoveryWorkspace,
        ctx: &ExecutionContext,
    ) -> Result<CpdagDiscoveryResult, DiscoveryError> {
        self.admit_frame(frame, variables, ctx)?;
        let alpha = self.engine.constraints.alpha;
        let max_lag = self.engine.constraints.temporal.max_lag.raw();

        let threads = ctx.parallelism.max_threads.get().max(1);
        let compiled = self.engine.constraints.compile(variables)?;
        // Keep masks cached for another frame of this shape must not be replayed on this one.
        workspace.keep_cache.clear();
        {
            let cols: Vec<&[f64]> = (0..frame.ncols()).map(|i| frame.column(i)).collect();
            workspace.prepared_ci = Some(crate::ci::prepare_ci(
                &*self.engine.ci,
                &cols,
                self.engine.constraints.significance,
                ctx,
            )?);
        }

        // --- Step 1: lagged-only PC1 → B̂⁻ ---
        let (lagged_parents, mut iterations, mut ci_tests, mut sepsets) =
            lagged_pc1_parents(&self.engine, frame, variables, workspace, ctx, threads)?;

        // --- Step 2: contemporaneous MCI phase ---
        let search = LaggedSearch { frame, variables, compiled: &compiled };
        // Every FDR scope uses the full predeclared allowed-edge family. Scope exclusion
        // belongs to thresholding; screening must never shrink its denominator.
        let complete_family = self.fdr.is_some();
        let (scored, contemp_sepsets, contemp_tests, truncated) = contemp_mci_phase_inner(
            &self.engine,
            search,
            &lagged_parents,
            workspace,
            ctx,
            None,
            complete_family,
        )?;
        ci_tests += contemp_tests;
        let _ = truncated;
        iterations.push(DiscoveryIteration {
            label: Arc::from("pcmci_plus.contemp_mci"),
            ci_tests: contemp_tests,
        });
        for (k, v) in contemp_sepsets {
            sepsets.insert(k, v);
        }

        let fdr_diagnostic = crate::ci::fdr_resolution_diagnostic(
            &*self.engine.ci,
            self.engine.constraints.significance,
            frame.n_effective(),
            alpha,
            crate::evidence::fdr_family_size(&scored, self.fdr),
        );
        let scored = self
            .engine
            .constraints
            .with_required_links(threshold_scored_links(scored.clone(), self.fdr, alpha), &scored);
        let scored = symmetrize_contemporaneous_links(
            self.engine.constraints.with_mirrored_contemporaneous(scored),
        );

        let mut cpdag = cpdag_from_scored_links(&scored, variables, max_lag)?;
        let node_ids = lagged_node_index(cpdag.nodes());
        let mut state = orientation_state_from_sepsets(&node_ids, &sepsets);

        // Background knowledge orients first, as in static PC: the collider rule then records a
        // conflict instead of overriding a fixed direction.
        orient_fixed_directions(
            &mut cpdag,
            &self.engine.constraints,
            variables,
            &node_ids,
            &mut state,
        )?;

        // --- Step 3: majority collider (with subset re-tests) ---
        let (majority_delta, majority_tests) = orient_majority_colliders(
            &self.engine,
            frame,
            &lagged_parents,
            &mut cpdag,
            &mut state,
            workspace,
            ctx,
        )?;
        ci_tests += majority_tests;
        iterations.push(DiscoveryIteration {
            label: Arc::from("pcmci_plus.majority_collider"),
            ci_tests: majority_tests,
        });

        // --- Step 4: Meek R1–R4 contemporaneous only ---
        let rules: [&dyn OrientationRule<antecedent_graph::TemporalCpdag>; 4] =
            [&ContempMeekR1, &ContempMeekR2, &ContempMeekR3, &ContempMeekR4];
        let meek_delta = run_orientation_to_fixed_point(&mut cpdag, &rules, &mut state)?;

        let algorithm = algorithm_record(
            "pcmci_plus",
            format!(
                "alpha={},max_lag={},fdr={:?},min_lag={},collider=majority,meek=r1-r4-contemp{}{}",
                alpha,
                max_lag,
                self.fdr,
                self.engine.constraints.temporal.min_lag.raw(),
                self.engine.constraints.knowledge_config(),
                if complete_family {
                    ",multiplicity_family=all_allowed_edges_mci_max_p_missing_p1.v1"
                } else {
                    ""
                }
            ),
        );
        let evidence = cpdag_evidence_from_oriented(cpdag.clone(), scored, &sepsets);
        let review = TemporalCpdagReview::from_cpdag(cpdag, algorithm.id.clone());
        let links_retained = evidence.links.len();
        let mut diagnostics: Vec<_> = fdr_diagnostic.into_iter().collect();
        debug_assert_eq!(truncated, 0, "truncated MCI is refused before a result is built");
        push_diagnostic(
            &mut diagnostics,
            "pcmci_plus.cpdag",
            format!(
                "oriented temporal CPDAG with {} nodes ({} directed, {} undirected pending orientation)",
                evidence.graph.node_count(),
                evidence.graph.directed_edge_count(),
                review.pending_undirected.len()
            ),
        );
        let conflicts = state.conflicts + majority_delta.conflicts + meek_delta.conflicts;
        if conflicts > 0 {
            push_diagnostic(
                &mut diagnostics,
                "orientation.conflicts",
                format!(
                    "{conflicts} orientation conflict(s) recorded (cycle, opposite direction, or ambiguous majority); edges left unmarked where conflicting"
                ),
            );
        }

        Ok(CpdagDiscoveryResult {
            evidence,
            review,
            algorithm,
            assumptions: discovery_assumptions("pcmci_plus", true),
            iterations,
            diagnostics,
            performance: with_links_retained(
                DiscoveryPerformanceRecord {
                    ci_tests,
                    links_retained: 0,
                    targets: variables.len() as u64,
                    lagged_frame_bytes: frame.values_bytes(),
                    worker_threads: threads,
                },
                links_retained,
            ),
            sepsets,
        })
    }
}

/// Orient the undirected contemporaneous edges whose direction background knowledge fixes
/// (a required link, or exactly one forbidden direction, a tier included). Knowledge that would
/// close a directed cycle is recorded as a conflict. Pairs with no edge are left alone.
fn orient_fixed_directions(
    cpdag: &mut antecedent_graph::TemporalCpdag,
    constraints: &DiscoveryConstraints,
    variables: &[VariableId],
    node_ids: &HashMap<(u32, u32), DenseNodeId>,
    state: &mut OrientationState,
) -> Result<(), DiscoveryError> {
    let mut delta = RuleDelta::default();
    for (i, &a) in variables.iter().enumerate() {
        for &b in &variables[i + 1..] {
            let Some(fixed) = constraints.static_direction(a, b) else {
                continue;
            };
            let (Some(&from), Some(&to)) =
                (node_ids.get(&(fixed.from.raw(), 0)), node_ids.get(&(fixed.to.raw(), 0)))
            else {
                continue;
            };
            if !cpdag.has_edge(from, to) {
                continue;
            }
            let premise = format!("background knowledge: {}→{}", fixed.from.raw(), fixed.to.raw());
            try_orient_undirected(cpdag, state, &mut delta, from, to, premise)?;
        }
    }
    Ok(())
}

type AdjMap = HashMap<VariableId, Vec<(VariableId, Lag)>>;
type ScoreMap = HashMap<(VariableId, Lag, VariableId), (f64, f64)>;

/// Lagged-only PC1 parent selection (\(\widehat{\mathcal{B}}^-\)).
///
/// # Errors
///
/// Engine / CI failures.
#[allow(clippy::type_complexity, reason = "one-off tuple returned from a single private helper")]
pub(crate) fn lagged_pc1_parents(
    engine: &PcmciEngine,
    frame: &LaggedFrame,
    variables: &[VariableId],
    workspace: &mut DiscoveryWorkspace,
    ctx: &ExecutionContext,
    threads: u32,
) -> Result<
    (Vec<(VariableId, Vec<(VariableId, Lag)>)>, Vec<DiscoveryIteration>, u64, PcSepsets),
    DiscoveryError,
> {
    let mut lagged_constraints = engine.constraints.clone();
    if lagged_constraints.temporal.min_lag.raw() == 0 {
        lagged_constraints.temporal.min_lag = Lag::from_raw(1);
    }
    if lagged_constraints.temporal.min_lag.raw() > lagged_constraints.temporal.max_lag.raw() {
        let empty: Vec<_> = variables.iter().map(|&t| (t, Vec::new())).collect();
        return Ok((empty, Vec::new(), 0, PcSepsets::default()));
    }
    let lagged_engine = PcmciEngine {
        constraints: lagged_constraints,
        ci: Arc::clone(&engine.ci),
        column_blocks: Arc::clone(&engine.column_blocks),
    };
    let lagged_compiled = lagged_engine.constraints.compile(variables)?;
    let (parents, iters, tests) = lagged_engine.select_parents_all(
        frame,
        variables,
        &lagged_compiled,
        workspace,
        ctx,
        threads,
    )?;
    let sep = std::mem::take(&mut workspace.sepsets);
    Ok((parents, iters, tests, sep))
}

/// Contemporaneous + lagged MCI skeleton (Runge 2020 Alg. 2 / pinned baseline `contemp_conds`).
///
/// Initializes adjacencies with \(\widehat{\mathcal{B}}^-\) lagged parents plus all
/// contemporaneous pairs; removes edges by PC1-style tests whose contemporaneous
/// conditioning sets are augmented with lagged parents of both endpoints (MCI).
///
/// When `search` is `Some`, only links for which `search(link)` is true are tested for
/// removal; other adjacencies stay as fixed conditioning parents (J-PCMCI+ phases).
#[allow(
    clippy::too_many_lines,
    reason = "one linear pass whose steps share local state; splitting it would thread the same locals through helpers"
)]
pub(crate) fn contemp_mci_phase(
    engine: &PcmciEngine,
    search_space: LaggedSearch<'_>,
    lagged_parents: &[(VariableId, Vec<(VariableId, Lag)>)],
    workspace: &mut DiscoveryWorkspace,
    ctx: &ExecutionContext,
    search: Option<&dyn Fn(LaggedLink) -> bool>,
    complete_family: bool,
) -> Result<(Vec<ScoredLink>, PcSepsets, u64, u64), DiscoveryError> {
    contemp_mci_phase_inner(
        engine,
        search_space,
        lagged_parents,
        workspace,
        ctx,
        search,
        complete_family,
    )
}

fn initial_mci_adjacency(
    search_space: LaggedSearch<'_>,
    lagged_parents: &[(VariableId, Vec<(VariableId, Lag)>)],
) -> AdjMap {
    let LaggedSearch { variables, compiled, .. } = search_space;
    let mut adj: AdjMap = HashMap::new();
    for &t in variables {
        let mut parents = parents_of_target(lagged_parents, t).to_vec();
        for &v in variables {
            if v == t {
                continue;
            }
            let link = LaggedLink {
                source: v,
                source_lag: Lag::CONTEMPORANEOUS,
                target: t,
                target_lag: Lag::CONTEMPORANEOUS,
            };
            if compiled.allows(link) && !parents.contains(&(v, Lag::CONTEMPORANEOUS)) {
                parents.push((v, Lag::CONTEMPORANEOUS));
            }
        }
        adj.insert(t, parents);
    }

    adj
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "keep the declared family and adaptive MCI search together; legacy wrappers preserve their protocol"
)]
fn contemp_mci_phase_inner(
    engine: &PcmciEngine,
    search_space: LaggedSearch<'_>,
    lagged_parents: &[(VariableId, Vec<(VariableId, Lag)>)],
    workspace: &mut DiscoveryWorkspace,
    ctx: &ExecutionContext,
    search: Option<&dyn Fn(LaggedLink) -> bool>,
    complete_family: bool,
) -> Result<(Vec<ScoredLink>, PcSepsets, u64, u64), DiscoveryError> {
    let LaggedSearch { frame, variables, compiled } = search_space;
    let alpha = engine.constraints.alpha;
    let max_cond = engine.constraints.max_cond_size;
    let mut adj = initial_mci_adjacency(search_space, lagged_parents);

    let mut scores: ScoreMap = HashMap::new();
    let mut sepsets: PcSepsets = HashMap::new();
    let mut ci_tests = 0u64;
    let mut truncated = 0u64;
    let mut min_stat: HashMap<(VariableId, VariableId, Lag), f64> = HashMap::new();

    for cond_size in 0..=max_cond {
        let mut removed: Vec<(VariableId, VariableId, Lag)> = Vec::new();
        let targets: Vec<VariableId> = variables.to_vec();
        for &target in &targets {
            let Some(parents) = adj.get(&target).cloned() else {
                continue;
            };
            if parents.is_empty() || parents.len() <= cond_size {
                continue;
            }
            // Rank by descending |stat| for PC1 strongest-q selection.
            let mut order = parents.clone();
            order.sort_by(|a, b| {
                let sa = min_stat.get(&(target, a.0, a.1)).copied().unwrap_or(f64::INFINITY);
                let sb = min_stat.get(&(target, b.0, b.1)).copied().unwrap_or(f64::INFINITY);
                sb.total_cmp(&sa).then_with(|| (a.0.raw(), a.1.raw()).cmp(&(b.0.raw(), b.1.raw())))
            });

            for pi in 0..order.len() {
                let (src, slag) = order[pi];
                let link = LaggedLink {
                    source: src,
                    source_lag: slag,
                    target,
                    target_lag: Lag::CONTEMPORANEOUS,
                };
                if search.is_some_and(|f| !f(link)) {
                    continue;
                }
                // Contemporaneous conditions only (Alg. 2); lagged MCI parents always added.
                let contemp_others: Vec<(VariableId, Lag)> = order
                    .iter()
                    .enumerate()
                    .filter(|(j, (v, l))| {
                        *j != pi
                            && l.is_contemporaneous()
                            && !(*v == src && slag.is_contemporaneous())
                    })
                    .map(|(_, x)| *x)
                    .take(cond_size)
                    .collect();

                let lagged_tgt = parents_of_target(lagged_parents, target);
                let lagged_src = parents_of_target(lagged_parents, src);
                // Reserve room for S *before* building the lagged MCI block, rather than
                // appending S and truncating the combined set. Truncation drops from the
                // tail, which is the lagged block — the fixed control set that makes the MCI
                // test valid under autocorrelation — so the old order evicted mandatory
                // conditions in favour of the optional candidate set.
                let s_budget =
                    ci_conditioning_capacity(frame, ctx).saturating_sub(contemp_others.len());
                let dropped =
                    mci_conditioning(link, lagged_tgt, lagged_src, s_budget, &mut workspace.others);
                truncated += dropped;
                refuse_truncated_mci(dropped)?;
                // S first, strongest candidate first: `contemp_others` is already sorted by
                // descending |stat|, so pushing it as a block preserves that order. The old
                // `insert(0, …)` per element reversed it, inverting the ranking the sort
                // exists to establish.
                let mut merged: Vec<(VariableId, Lag)> =
                    Vec::with_capacity(contemp_others.len() + workspace.others.len());
                merged.extend_from_slice(&contemp_others);
                for &c in &workspace.others {
                    if !merged.contains(&c) {
                        merged.push(c);
                    }
                }
                workspace.others = merged;

                let cond = std::mem::take(&mut workspace.others);
                let link = LaggedLink {
                    source: src,
                    source_lag: slag,
                    target,
                    target_lag: Lag::CONTEMPORANEOUS,
                };
                let result = engine.ci_statistic(frame, link, &cond, workspace, ctx);
                workspace.others = cond;
                let outcome = result?;
                ci_tests += 1;
                // An untestable query carries no information: it neither scores nor removes
                // the link, and an unscored candidate enters the family with p = 1.
                let Some((stat, p)) = outcome else {
                    continue;
                };
                let key_stat = (target, src, slag);
                let prev = min_stat.get(&key_stat).copied().unwrap_or(f64::INFINITY);
                min_stat.insert(key_stat, prev.min(stat.abs()));

                let sk = (src, slag, target);
                let entry = scores.entry(sk).or_insert((0.0, 0.0));
                if p >= entry.0 {
                    *entry = (p, stat);
                }

                if p > alpha && !compiled.requires(link) {
                    removed.push((target, src, slag));
                    sepsets.insert(
                        (src, slag, target, Lag::CONTEMPORANEOUS),
                        Arc::from(workspace.others.as_slice()),
                    );
                }
            }
        }
        for (target, src, slag) in removed {
            if let Some(list) = adj.get_mut(&target) {
                list.retain(|&p| p != (src, slag));
            }
        }
        let any_left = adj.values().any(|p| p.len() > cond_size);
        if !any_left {
            break;
        }
    }

    if complete_family {
        // The family is declared before any PC1/MCI tests: every allowed source/lag/target
        // link. A PC1-removed or otherwise untested MCI candidate gets p=1, never silently
        // disappears from the denominator. Tested edges use max p over their MCI tests;
        // an edge removed by a separating test therefore cannot reappear after adjustment.
        let scored = declared_mci_family(&engine.constraints, variables, &scores)
            .into_iter()
            .filter(|scored| search.is_none_or(|predicate| predicate(scored.link)))
            .collect();
        return Ok((scored, sepsets, ci_tests, truncated));
    }

    let scored = scored_surviving_mci_links(variables, &adj, &scores, search);
    Ok((scored, sepsets, ci_tests, truncated))
}

fn scored_surviving_mci_links(
    variables: &[VariableId],
    adj: &AdjMap,
    scores: &ScoreMap,
    search: Option<&dyn Fn(LaggedLink) -> bool>,
) -> Vec<ScoredLink> {
    // Legacy protocol: emit surviving adjacencies (conservative p = max over tests).
    // Fixed (non-search) links are omitted unless they have scores from a prior test.
    // Targets in declared variable order: the order of the scored links fixes the order edges
    // enter the graph, so iterating the map would make the returned graph depend on hashing.
    let mut scored = Vec::new();
    for target in variables.iter().copied() {
        let Some(parents) = adj.get(&target) else {
            continue;
        };
        for &(src, slag) in parents {
            let link = LaggedLink {
                source: src,
                source_lag: slag,
                target,
                target_lag: Lag::CONTEMPORANEOUS,
            };
            if search.is_some_and(|f| !f(link)) {
                continue;
            }
            let Some(&(p, stat)) = scores.get(&(src, slag, target)) else {
                continue;
            };
            scored.push(ScoredLink { link, statistic: stat, p_value: p, adjusted_p_value: None });
        }
    }
    scored
}

fn declared_mci_family(
    constraints: &DiscoveryConstraints,
    variables: &[VariableId],
    scores: &HashMap<(VariableId, Lag, VariableId), (f64, f64)>,
) -> Vec<ScoredLink> {
    let mut family = Vec::new();
    for &target in variables {
        for (source, source_lag) in constraints.candidate_sources(variables, target) {
            let link = LaggedLink { source, source_lag, target, target_lag: Lag::CONTEMPORANEOUS };
            let (p_value, statistic) =
                scores.get(&(source, source_lag, target)).copied().unwrap_or((1.0, 0.0));
            family.push(ScoredLink { link, statistic, p_value, adjusted_p_value: None });
        }
    }
    family.sort_by_key(|s| (s.link.target.raw(), s.link.source.raw(), s.link.source_lag.raw()));
    family
}

/// Majority collider orientation with contemporaneous-neighbor subset re-tests.
///
/// Matches pinned baseline `contemp_collider_rule='majority'`. Conflicts / ambiguous triples
/// are recorded out-of-band (`conflict_edges`) and conflicting edges are marked `x-x`.
///
/// Returns the orientation delta and the number of distinct CI tests the votes ran: the same
/// `(a, b, S)` test recurs under several centres, and each is run and counted once.
pub(crate) fn orient_majority_colliders(
    engine: &PcmciEngine,
    frame: &LaggedFrame,
    lagged_parents: &[(VariableId, Vec<(VariableId, Lag)>)],
    graph: &mut antecedent_graph::TemporalCpdag,
    state: &mut OrientationState,
    workspace: &mut DiscoveryWorkspace,
    ctx: &ExecutionContext,
) -> Result<(RuleDelta, u64), DiscoveryError> {
    let alpha = engine.constraints.alpha;
    let max_cond = engine.constraints.max_cond_size;
    let mut delta = RuleDelta { fixed_point: true, ..RuleDelta::default() };
    let mut memo = CiMemo::default();
    // Every vote uses the same skeleton. Earlier collider orientations must not
    // remove candidate conditioning neighbors or later unshielded triples.
    let skeleton = graph.clone();
    let n = skeleton.node_count();

    let mut contemp_nodes = Vec::new();
    for i in 0..n {
        let id = DenseNodeId::from_raw(crate::indexing::dense_u32(i));
        if is_contemp_node(&skeleton, id) {
            contemp_nodes.push(id);
        }
    }

    for &c in &contemp_nodes {
        let neighbors: Vec<DenseNodeId> = skeleton
            .undirected_neighbors(c)
            .into_iter()
            .filter(|&nb| is_contemp_node(&skeleton, nb))
            .collect();
        let mut legs: Vec<(DenseNodeId, bool)> = neighbors.iter().map(|&nb| (nb, true)).collect();
        for p in skeleton.parents(c) {
            if !legs.iter().any(|(x, _)| *x == p) {
                legs.push((p, false));
            }
        }

        for i in 0..legs.len() {
            for j in (i + 1)..legs.len() {
                let (a, a_und) = legs[i];
                let (b, b_und) = legs[j];
                if !a_und && !b_und {
                    continue;
                }
                if skeleton.has_edge(a, b) {
                    continue;
                }
                let vote = MajorityVote { a, b, c, max_cond, alpha };
                let (n_sep, n_with_c) = majority_sep_counts(
                    engine,
                    frame,
                    lagged_parents,
                    &skeleton,
                    &vote,
                    &mut memo,
                    workspace,
                    ctx,
                )?;
                if n_sep == 0 {
                    // No subset separated a,b: collider status unknown — not a definite
                    // non-collider for Meek R1. Conflict-on-non-edge alone is not enough.
                    state.mark_ambiguous_triple(a, c, b);
                    state.record_conflict(&mut delta, a, b, "ambiguous_majority");
                    continue;
                }
                // Integer counts: a tie (`2 * n_with_c == n_sep`) and a collider
                // (`2 * n_with_c < n_sep`) are exact. The quotient used in the premise
                // string is not, but for every `u32` pair it lands on the same side of
                // 1/2 as the integer test (the gap is at least `1/(2 n_sep)`, far above
                // an ulp at 0.5).
                let frac = f64::from(n_with_c) / f64::from(n_sep);
                if n_with_c.saturating_mul(2) == n_sep {
                    state.mark_ambiguous_triple(a, c, b);
                    state.record_conflict(&mut delta, a, b, "ambiguous_majority");
                    continue;
                }
                if majority_is_collider(n_with_c, n_sep) {
                    // Collider at c.
                    if a_und {
                        let premise = format!(
                            "majority.collider: {}→{}←{} (frac={frac:.2})",
                            a.raw(),
                            c.raw(),
                            b.raw()
                        );
                        orient_majority_leg(graph, state, &mut delta, a, c, premise)?;
                    }
                    if b_und {
                        let premise = format!(
                            "majority.collider: {}→{}←{} (frac={frac:.2})",
                            a.raw(),
                            c.raw(),
                            b.raw()
                        );
                        orient_majority_leg(graph, state, &mut delta, b, c, premise)?;
                    }
                }
            }
        }
    }
    Ok((delta, memo.computed))
}

/// Orient leg `endpoint → c` if the edge is still undirected.
///
/// `legs` in [`orient_majority_colliders`] comes from the frozen input skeleton, so a
/// leg flagged undirected there may already have been oriented by an earlier collider. Re-read the edge's current state
/// instead of trusting that stale flag: no-op if already oriented `endpoint → c`
/// (consistent with this collider's conclusion), record a conflict if somehow oriented the
/// opposite way, and otherwise orient it as before.
fn orient_majority_leg(
    graph: &mut antecedent_graph::TemporalCpdag,
    state: &mut OrientationState,
    delta: &mut RuleDelta,
    endpoint: DenseNodeId,
    c: DenseNodeId,
    premise: impl Into<Arc<str>>,
) -> Result<(), DiscoveryError> {
    match classify_collider_leg(graph, endpoint, c) {
        ColliderLegState::Settled => {
            // Already oriented endpoint → c by an earlier pair sharing this leg, or already
            // pinned as a conflict by one; either way, nothing to do.
        }
        ColliderLegState::Opposite => {
            // Oriented the opposite way — conflict.
            state.record_conflict(delta, endpoint, c, "opposite_direction");
            if graph.mark_conflict(endpoint, c).is_ok() {
                delta.edges_changed += 1;
                delta.fixed_point = false;
            }
        }
        ColliderLegState::Undirected => {
            let _ = try_orient_undirected(graph, state, delta, endpoint, c, premise)?;
        }
    }
    Ok(())
}

/// Collider at `c` when strictly fewer than half the separating sets contain it.
///
/// See the call in [`orient_majority_colliders`]: this matches `frac < 0.5` for every
/// `u32` count, and it does not change which edge the vote orients.
fn majority_is_collider(n_with_c: u32, n_sep: u32) -> bool {
    u64::from(n_with_c).saturating_mul(2) < u64::from(n_sep)
}

pub(crate) fn is_contemp_node(graph: &antecedent_graph::TemporalCpdag, id: DenseNodeId) -> bool {
    crate::orientation::is_contemporaneous_node(graph, id)
}

fn node_var_lag(
    graph: &antecedent_graph::TemporalCpdag,
    id: DenseNodeId,
) -> Option<(VariableId, Lag)> {
    match graph.nodes().get(id.raw() as usize) {
        Some(NodeRef::Lagged { variable, lag }) => Some((*variable, *lag)),
        Some(NodeRef::Context { variable, .. }) => Some((*variable, Lag::CONTEMPORANEOUS)),
        _ => None,
    }
}

/// One majority-rule vote on the unshielded triple `a — c — b`: separation subsets of up to
/// `max_cond` conditioners are accepted at level `alpha`.
struct MajorityVote {
    a: DenseNodeId,
    b: DenseNodeId,
    c: DenseNodeId,
    max_cond: usize,
    alpha: f64,
}

#[allow(
    clippy::too_many_arguments,
    reason = "the engine, frame, graph, vote and the run's memo and workspace are independent borrows of one majority pass"
)]
fn majority_sep_counts(
    engine: &PcmciEngine,
    frame: &LaggedFrame,
    lagged_parents: &[(VariableId, Vec<(VariableId, Lag)>)],
    graph: &antecedent_graph::TemporalCpdag,
    vote: &MajorityVote,
    memo: &mut CiMemo,
    workspace: &mut DiscoveryWorkspace,
    ctx: &ExecutionContext,
) -> Result<(u32, u32), DiscoveryError> {
    let MajorityVote { a, b, c, max_cond, alpha } = *vote;
    let (va, la) = node_var_lag(graph, a)
        .ok_or_else(|| DiscoveryError::unsupported("majority collider: missing node a"))?;
    let (vb, lb) = node_var_lag(graph, b)
        .ok_or_else(|| DiscoveryError::unsupported("majority collider: missing node b"))?;
    let (vc, lc) = node_var_lag(graph, c)
        .ok_or_else(|| DiscoveryError::unsupported("majority collider: missing node c"))?;

    // Candidate contemporaneous neighbors of a (excl b) and of b (excl a). `c` itself must
    // remain eligible: the majority vote asks "of the subsets that separate a and b, what
    // fraction contain c?", so excluding c from `cand` would make that fraction always 0.
    // `c` may not turn up via `undirected_neighbors` at all (a leg into c can already be
    // directed), so it is added explicitly below rather than merely un-excluded here.
    let mut cand: Vec<(VariableId, Lag)> = Vec::new();
    for n in graph.undirected_neighbors(a) {
        if n == b {
            continue;
        }
        if let Some((v, l)) = node_var_lag(graph, n)
            && l.is_contemporaneous()
            && !cand.contains(&(v, l))
        {
            cand.push((v, l));
        }
    }
    for n in graph.undirected_neighbors(b) {
        if n == a {
            continue;
        }
        if let Some((v, l)) = node_var_lag(graph, n)
            && l.is_contemporaneous()
            && !cand.contains(&(v, l))
        {
            cand.push((v, l));
        }
    }
    if lc.is_contemporaneous() && !cand.contains(&(vc, lc)) {
        cand.push((vc, lc));
    }

    let mut n_sep = 0u32;
    let mut n_with_c = 0u32;
    let c_key = (vc, lc);
    let link = LaggedLink { source: va, source_lag: la, target: vb, target_lag: lb };
    let mut others = Vec::new();
    // Whether `c` is in the candidate part `S` of each generated set, in generation order.
    let s_has_c = std::cell::RefCell::new(std::collections::VecDeque::new());
    // Reserve room for S *before* building the lagged MCI block (same honesty as the
    // contemporaneous MCI phase): truncating after appending S would drop lagged parents from
    // the tail.
    let capacity = ci_conditioning_capacity(frame, ctx);
    let sets = (0..=max_cond.min(cand.len())).flat_map(|q| Combinations::new(&cand, q)).map(|s| {
        let s_budget = capacity.saturating_sub(s.len());
        let dropped = mci_conditioning(
            link,
            parents_of_target(lagged_parents, vb),
            parents_of_target(lagged_parents, va),
            s_budget,
            &mut others,
        );
        refuse_truncated_mci(dropped)?;
        s_has_c.borrow_mut().push_back(s.contains(&c_key));
        let mut merged: Vec<(VariableId, Lag)> = Vec::with_capacity(s.len() + others.len());
        merged.extend_from_slice(&s);
        for &x in &others {
            if !merged.contains(&x) {
                merged.push(x);
            }
        }
        Ok(merged)
    });
    engine.scan_ci_sets(
        CiProbe { frame, link },
        sets,
        memo,
        workspace,
        ctx,
        |_cond, _stat, p| {
            let has_c = s_has_c.borrow_mut().pop_front() == Some(true);
            if p > alpha {
                n_sep = n_sep.saturating_add(1);
                if has_c {
                    n_with_c = n_with_c.saturating_add(1);
                }
            }
            std::ops::ControlFlow::<()>::Continue(())
        },
    )?;
    Ok((n_sep, n_with_c))
}

#[cfg(test)]
mod tests {
    use antecedent_core::{
        CausalSchemaBuilder, ExecutionContext, MeasurementSpec, RoleHint, SmallRoleSet, ValueType,
    };
    use antecedent_data::{
        Float64Column, OwnedColumn, OwnedColumnarStorage, SamplingRegularity, TimeIndex,
        TimeSeriesData, ValidityBitmap,
    };

    use antecedent_graph::TemporalCpdag;
    use antecedent_stats::{
        CiBatchRequest, CiBatchResult, CiResult, CiWorkspace, ConditionalIndependence,
        PreparedCiTest, StatsError,
    };

    use super::*;
    use crate::constraints::TemporalConstraints;

    #[test]
    fn full_mci_multiplicity_uses_the_declared_family_including_removed_edges() {
        use antecedent_stats::MultipleTestingMethod;
        let ids = [VariableId::from_raw(0), VariableId::from_raw(1), VariableId::from_raw(2)];
        let mut constraints = DiscoveryConstraints::default();
        constraints.temporal.min_lag = Lag::CONTEMPORANEOUS;
        constraints.temporal.max_lag = Lag::from_raw(1);
        let scores = HashMap::from([
            ((ids[0], Lag::from_raw(1), ids[1]), (0.00001, 5.0)),
            ((ids[0], Lag::CONTEMPORANEOUS, ids[1]), (0.04, 2.0)),
            ((ids[1], Lag::CONTEMPORANEOUS, ids[0]), (0.04, 2.0)),
        ]);
        let family = declared_mci_family(&constraints, &ids, &scores);
        // Independently enumerated: nine one-lag source/target pairs, and six
        // directed contemporary pairs. PC1 removal never reduces this 15-test family.
        assert_eq!(family.len(), 15);
        let expected: std::collections::BTreeSet<_> = (0..3)
            .flat_map(|source| {
                (0..3).flat_map(move |target| {
                    (0..=1)
                        .filter(move |lag| *lag != 0 || source != target)
                        .map(move |lag| (source, lag, target))
                })
            })
            .collect();
        let actual = family
            .iter()
            .map(|s| (s.link.source.raw(), s.link.source_lag.raw(), s.link.target.raw()))
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(expected, actual);
        assert_eq!(family.iter().filter(|s| s.p_value.to_bits() == 1.0_f64.to_bits()).count(), 12);
        let selected: Vec<_> = family.iter().filter(|s| s.p_value < 1.0).copied().collect();
        let bh = Some(FdrAdjustment::bh().with_exclude_contemporaneous(false));
        assert_eq!(threshold_scored_links(selected, bh, 0.05).len(), 3);
        assert_eq!(threshold_scored_links(family.clone(), bh, 0.05).len(), 1);
        let holm = Some(FdrAdjustment {
            method: MultipleTestingMethod::Holm,
            exclude_contemporaneous: false,
        });
        let kept = threshold_scored_links(family, holm, 0.05);
        assert_eq!(kept.len(), 1);
        assert!((kept[0].adjusted_p_value.unwrap() - 0.00015).abs() < 1e-12);
    }

    #[test]
    fn default_lag_only_fdr_uses_the_declared_mci_family() {
        let (data, variables) = tiny_xy(50);
        let result = PcmciPlus::new()
            .with_constraints(DiscoveryConstraints {
                temporal: TemporalConstraints {
                    min_lag: Lag::CONTEMPORANEOUS,
                    max_lag: Lag::from_raw(1),
                },
                max_cond_size: 0,
                ..DiscoveryConstraints::default()
            })
            .run_kernel(
                &data,
                &variables,
                &mut DiscoveryWorkspace::default(),
                &ExecutionContext::for_tests(8),
            )
            .unwrap();
        assert!(
            result
                .algorithm
                .config
                .contains("multiplicity_family=all_allowed_edges_mci_max_p_missing_p1.v1")
        );
    }

    #[test]
    fn pcmci_plus_records_its_declared_configuration_and_evidence_shape() {
        let cases: [(&str, fn()); 2] = [
            ("default lag-only FDR uses the declared MCI family", || {
                let (data, variables) = tiny_xy(50);
                let result = PcmciPlus::new()
                    .with_constraints(DiscoveryConstraints {
                        temporal: TemporalConstraints {
                            min_lag: Lag::CONTEMPORANEOUS,
                            max_lag: Lag::from_raw(1),
                        },
                        max_cond_size: 0,
                        ..DiscoveryConstraints::default()
                    })
                    .run_kernel(
                        &data,
                        &variables,
                        &mut DiscoveryWorkspace::default(),
                        &ExecutionContext::for_tests(8),
                    )
                    .unwrap();
                assert!(
                    result
                        .algorithm
                        .config
                        .contains("multiplicity_family=all_allowed_edges_mci_max_p_missing_p1.v1"),
                    "default lag-only FDR uses the declared MCI family"
                );
            }),
            ("evidence is a CPDAG with the majority collider and Meek rule config", || {
                let (data, vars) = tiny_xy(200);
                let plus =
                    PcmciPlus::new().with_fdr(false).with_constraints(DiscoveryConstraints {
                        temporal: TemporalConstraints {
                            max_lag: Lag::from_raw(1),
                            min_lag: Lag::CONTEMPORANEOUS,
                        },
                        alpha: 0.2,
                        max_cond_size: 2,
                        ..DiscoveryConstraints::default()
                    });
                let mut ws = DiscoveryWorkspace::default();
                let ctx = ExecutionContext::for_tests(7);
                let result = plus.run_kernel(&data, &vars, &mut ws, &ctx).unwrap();
                assert_eq!(result.algorithm.id.as_ref(), "pcmci_plus");
                assert!(result.evidence.graph.node_count() >= 2, "evidence has both variables");
                assert_eq!(
                    result.review.graph.node_count(),
                    result.evidence.graph.node_count(),
                    "review graph matches evidence graph"
                );
                assert!(result.algorithm.config.as_ref().contains("collider=majority"));
                assert!(result.algorithm.config.as_ref().contains("meek=r1-r4-contemp"));
            }),
        ];
        for (case, run_case) in cases {
            eprintln!("case: {case}");
            run_case();
        }
    }

    #[test]
    #[allow(clippy::float_cmp, reason = "the fixture checks an exact boundary")]
    fn declared_mci_phase_family_respects_its_search_predicate() {
        let (data, variables) = tiny_abc(10);
        let ctx = ExecutionContext::for_tests(4);
        let frame = LaggedFrame::from_series(&data, &variables, 1, &ctx.kernel_policy).unwrap();
        let engine = PcmciEngine::new().with_ci(Arc::new(AlwaysIndependent)).with_constraints(
            DiscoveryConstraints {
                temporal: TemporalConstraints {
                    min_lag: Lag::CONTEMPORANEOUS,
                    max_lag: Lag::from_raw(1),
                },
                max_cond_size: 0,
                ..DiscoveryConstraints::default()
            },
        );
        let compiled = engine.constraints.compile(&variables).unwrap();
        let phase = |link: LaggedLink| link.source == variables[0] && link.target == variables[1];
        let (family, _, _, _) = contemp_mci_phase_inner(
            &engine,
            LaggedSearch { frame: &frame, variables: &variables, compiled: &compiled },
            &[],
            &mut DiscoveryWorkspace::default(),
            &ctx,
            Some(&phase),
            true,
        )
        .unwrap();
        assert_eq!(family.len(), 2);
        assert!(family.iter().all(|scored| phase(scored.link)));
        assert!(
            family.iter().any(|scored| scored.link.source_lag.raw() == 1 && scored.p_value == 1.0)
        );
    }

    fn tiny_xy(n: usize) -> (TimeSeriesData, Vec<VariableId>) {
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
            SmallRoleSet::from_hint(RoleHint::Context),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
        let schema = b.build().unwrap();
        let mut x = vec![0.0; n];
        let mut y = vec![0.0; n];
        for t in 1..n {
            x[t] = 0.5 * x[t - 1] + 0.1 * (t as f64).sin();
            y[t] = 0.7 * x[t] + 0.2 * y[t - 1] + 0.05 * (t as f64).cos();
        }
        let cols = vec![
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(0),
                    Arc::from(x),
                    ValidityBitmap::all_valid(n),
                )
                .unwrap(),
            ),
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(1),
                    Arc::from(y),
                    ValidityBitmap::all_valid(n),
                )
                .unwrap(),
            ),
        ];
        let storage = OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap();
        let data = TimeSeriesData::try_new(
            storage,
            TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: n },
        )
        .unwrap();
        (data, vec![VariableId::from_raw(0), VariableId::from_raw(1)])
    }

    #[test]
    fn pcmci_plus_evidence_is_cpdag() {
        let (data, vars) = tiny_xy(200);
        let plus = PcmciPlus::new().with_fdr(false).with_constraints(DiscoveryConstraints {
            temporal: TemporalConstraints {
                max_lag: Lag::from_raw(1),
                min_lag: Lag::CONTEMPORANEOUS,
            },
            alpha: 0.2,
            max_cond_size: 2,
            ..DiscoveryConstraints::default()
        });
        let mut ws = DiscoveryWorkspace::default();
        let ctx = ExecutionContext::for_tests(7);
        let result = plus.run_kernel(&data, &vars, &mut ws, &ctx).unwrap();
        assert_eq!(result.algorithm.id.as_ref(), "pcmci_plus");
        assert!(result.evidence.graph.node_count() >= 2);
        assert_eq!(result.review.graph.node_count(), result.evidence.graph.node_count());
        assert!(result.algorithm.config.as_ref().contains("collider=majority"));
        assert!(result.algorithm.config.as_ref().contains("meek=r1-r4-contemp"));
    }

    /// CI test double whose verdict depends only on whether `c_col` is present in the
    /// tested conditioning set — never on the data. Drives the majority-rule vote in
    /// [`majority_sep_counts`] deterministically in both directions:
    /// - `independent_iff_c_present = true`: `a ⫫ b | S` iff `c ∈ S` — chain/fork ground
    ///   truth (`a→c→b` or `a←c→b`): dependent marginally, independent once you condition
    ///   on `c`.
    /// - `independent_iff_c_present = false`: `a ⫫ b | S` iff `c ∉ S` — collider ground
    ///   truth (`a→c←b`): independent marginally, dependent once you condition on the
    ///   collider `c`.
    ///
    /// [`antecedent_stats::OracleCi`] can't exercise this: it decides purely from the
    /// `(x, y)` column pair and ignores the conditioning set, so every subset would return
    /// the same verdict and the vote would stay degenerate regardless of the fix.
    struct SepGivenC {
        c_col: usize,
        independent_iff_c_present: bool,
    }

    impl ConditionalIndependence for SepGivenC {
        fn test_batch(
            &self,
            prepared: &PreparedCiTest,
            request: &CiBatchRequest<'_>,
            _workspace: &mut CiWorkspace,
            _ctx: &ExecutionContext,
        ) -> Result<CiBatchResult, StatsError> {
            prepared.ensure_compatible(request)?;
            let request = &prepared.bind_request(request);
            let results = request
                .queries
                .iter()
                .map(|q| {
                    let cond = &request.z_flat[q.z_start..q.z_start + q.z_len];
                    let has_c = cond.contains(&self.c_col);
                    let independent = has_c == self.independent_iff_c_present;
                    CiResult {
                        statistic: if independent { 0.0 } else { 1.0 },
                        p_value: if independent { 1.0 } else { 0.0 },
                        df: 0.0,
                        ci: None,
                    }
                })
                .collect();
            Ok(CiBatchResult { results })
        }
    }

    /// Three contemporaneous variables `a`, `c`, `b`. Values are arbitrary — [`SepGivenC`]
    /// decides purely from which columns are in the conditioning set, never from the data.
    fn tiny_abc(n: usize) -> (TimeSeriesData, Vec<VariableId>) {
        tiny_variables(n, 3)
    }

    fn tiny_variables(n: usize, count: u32) -> (TimeSeriesData, Vec<VariableId>) {
        let mut b = CausalSchemaBuilder::new();
        for name in ["a", "c", "b", "d"].into_iter().take(count as usize) {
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
        let cols = (0..count)
            .map(|i| {
                let vals: Vec<f64> = (0..n).map(|t| t as f64 + f64::from(i)).collect();
                OwnedColumn::Float64(
                    Float64Column::new(
                        VariableId::from_raw(i),
                        Arc::from(vals),
                        ValidityBitmap::all_valid(n),
                    )
                    .unwrap(),
                )
            })
            .collect();
        let storage = OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap();
        let data = TimeSeriesData::try_new(
            storage,
            TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: n },
        )
        .unwrap();
        (data, (0..count).map(VariableId::from_raw).collect())
    }

    /// Unshielded triple `a — c — b` (no `a — b` edge) as a bare graph, plus the
    /// `DenseNodeId`s for `a`, `c`, `b` in that order.
    fn unshielded_triple() -> (TemporalCpdag, DenseNodeId, DenseNodeId, DenseNodeId) {
        let mut graph = TemporalCpdag::empty();
        let a = graph.add_lagged(VariableId::from_raw(0), Lag::CONTEMPORANEOUS).unwrap();
        let c = graph.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
        let b = graph.add_lagged(VariableId::from_raw(2), Lag::CONTEMPORANEOUS).unwrap();
        graph.insert_undirected(a, c).unwrap();
        graph.insert_undirected(c, b).unwrap();
        (graph, a, c, b)
    }

    /// Regression for "the majority rule never votes": `cand` used to exclude `c` from
    /// every candidate conditioning subset, so `n_with_c` was always 0 and `frac` could
    /// never land anywhere but < 0.5. With `c` correctly eligible, the vote swings both
    /// ways depending on whether the true separating set contains `c`.
    #[test]
    fn majority_sep_counts_votes_both_ways() {
        let ctx = ExecutionContext::for_tests(1);
        let (data, vars) = tiny_abc(5);
        let frame = LaggedFrame::from_series(&data, &vars, 0, &ctx.kernel_policy).unwrap();
        let c_col = frame.column_index(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
        let (graph, a, c, b) = unshielded_triple();

        // Collider ground truth: only the empty set separates a, b, and it never contains
        // c ⇒ vote must conclude collider (frac < 0.5).
        let collider_engine = PcmciEngine::new()
            .with_ci(Arc::new(SepGivenC { c_col, independent_iff_c_present: false }));
        let mut ws = DiscoveryWorkspace::default();
        let vote = MajorityVote { a, b, c, max_cond: 1, alpha: 0.05 };
        let (n_sep, n_with_c) = majority_sep_counts(
            &collider_engine,
            &frame,
            &[],
            &graph,
            &vote,
            &mut CiMemo::default(),
            &mut ws,
            &ctx,
        )
        .unwrap();
        assert_eq!((n_sep, n_with_c), (1, 0), "collider case: c must never appear in a sepset");
        assert!(majority_is_collider(n_with_c, n_sep));
        assert!(f64::from(n_with_c) / f64::from(n_sep) < 0.5);

        // Chain/fork ground truth: only {c} separates a, b ⇒ vote must conclude
        // non-collider (frac > 0.5) — unreachable before the fix.
        let chain_engine = PcmciEngine::new()
            .with_ci(Arc::new(SepGivenC { c_col, independent_iff_c_present: true }));
        let mut ws = DiscoveryWorkspace::default();
        let vote = MajorityVote { a, b, c, max_cond: 1, alpha: 0.05 };
        let (n_sep, n_with_c) = majority_sep_counts(
            &chain_engine,
            &frame,
            &[],
            &graph,
            &vote,
            &mut CiMemo::default(),
            &mut ws,
            &ctx,
        )
        .unwrap();
        assert_eq!((n_sep, n_with_c), (1, 1), "chain/fork case: every sepset must contain c");
        assert!(!majority_is_collider(n_with_c, n_sep));
        assert!(f64::from(n_with_c) / f64::from(n_sep) > 0.5);
    }

    /// End-to-end: a true chain/fork `a — c — b` must NOT be oriented as a collider by
    /// [`orient_majority_colliders`]. Before the fix this always fired as a collider,
    /// since `frac` was stuck at 0.0 regardless of ground truth.
    #[test]
    fn majority_vote_leaves_chain_undirected() {
        let ctx = ExecutionContext::for_tests(1);
        let (data, vars) = tiny_abc(5);
        let frame = LaggedFrame::from_series(&data, &vars, 0, &ctx.kernel_policy).unwrap();
        let c_col = frame.column_index(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
        let (mut graph, a, c, b) = unshielded_triple();
        let engine = PcmciEngine::new()
            .with_ci(Arc::new(SepGivenC { c_col, independent_iff_c_present: true }))
            .with_constraints(DiscoveryConstraints {
                alpha: 0.05,
                max_cond_size: 1,
                ..DiscoveryConstraints::default()
            });
        let mut state = OrientationState::default();
        let mut ws = DiscoveryWorkspace::default();
        orient_majority_colliders(&engine, &frame, &[], &mut graph, &mut state, &mut ws, &ctx)
            .unwrap();

        assert!(
            graph.edge_between(a, c).unwrap().parent_child().is_none(),
            "a—c must stay undirected"
        );
        assert!(
            graph.edge_between(b, c).unwrap().parent_child().is_none(),
            "b—c must stay undirected"
        );
    }

    /// End-to-end: a true collider `a → c ← b` IS oriented as a collider.
    #[test]
    fn majority_vote_orients_true_collider() {
        let ctx = ExecutionContext::for_tests(1);
        let (data, vars) = tiny_abc(5);
        let frame = LaggedFrame::from_series(&data, &vars, 0, &ctx.kernel_policy).unwrap();
        let c_col = frame.column_index(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
        let (mut graph, a, c, b) = unshielded_triple();
        let engine = PcmciEngine::new()
            .with_ci(Arc::new(SepGivenC { c_col, independent_iff_c_present: false }))
            .with_constraints(DiscoveryConstraints {
                alpha: 0.05,
                max_cond_size: 1,
                ..DiscoveryConstraints::default()
            });
        let mut state = OrientationState::default();
        let mut ws = DiscoveryWorkspace::default();
        orient_majority_colliders(&engine, &frame, &[], &mut graph, &mut state, &mut ws, &ctx)
            .unwrap();

        assert_eq!(graph.edge_between(a, c).unwrap().parent_child(), Some((a, c)));
        assert_eq!(graph.edge_between(b, c).unwrap().parent_child(), Some((b, c)));
    }

    /// End-to-end: a true chain/fork `a — c — b` must NOT be oriented as a collider by
    /// [`orient_majority_colliders`] (before the fix this always fired, since `frac` was stuck
    /// at 0.0 regardless of ground truth), while a true collider `a → c ← b` IS oriented.
    #[test]
    fn majority_vote_orients_a_true_collider_and_leaves_a_chain_undirected() {
        for (case, independent_iff_c_present, is_collider) in
            [("chain/fork", true, false), ("collider", false, true)]
        {
            let ctx = ExecutionContext::for_tests(1);
            let (data, vars) = tiny_abc(5);
            let frame = LaggedFrame::from_series(&data, &vars, 0, &ctx.kernel_policy).unwrap();
            let c_col = frame.column_index(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
            let (mut graph, a, c, b) = unshielded_triple();
            let engine = PcmciEngine::new()
                .with_ci(Arc::new(SepGivenC { c_col, independent_iff_c_present }))
                .with_constraints(DiscoveryConstraints {
                    alpha: 0.05,
                    max_cond_size: 1,
                    ..DiscoveryConstraints::default()
                });
            let mut state = OrientationState::default();
            let mut ws = DiscoveryWorkspace::default();
            orient_majority_colliders(&engine, &frame, &[], &mut graph, &mut state, &mut ws, &ctx)
                .unwrap();

            if is_collider {
                assert_eq!(
                    graph.edge_between(a, c).unwrap().parent_child(),
                    Some((a, c)),
                    "{case}: a→c must be oriented"
                );
                assert_eq!(
                    graph.edge_between(b, c).unwrap().parent_child(),
                    Some((b, c)),
                    "{case}: b→c must be oriented"
                );
            } else {
                assert!(
                    graph.edge_between(a, c).unwrap().parent_child().is_none(),
                    "{case}: a—c must stay undirected"
                );
                assert!(
                    graph.edge_between(b, c).unwrap().parent_child().is_none(),
                    "{case}: b—c must stay undirected"
                );
            }
        }
    }

    struct MarginalOnly;

    impl ConditionalIndependence for MarginalOnly {
        fn test_batch(
            &self,
            prepared: &PreparedCiTest,
            request: &CiBatchRequest<'_>,
            _workspace: &mut CiWorkspace,
            _ctx: &ExecutionContext,
        ) -> Result<CiBatchResult, StatsError> {
            prepared.ensure_compatible(request)?;
            let request = prepared.bind_request(request);
            let results = request
                .queries
                .iter()
                .map(|query| CiResult {
                    statistic: if query.z_len == 0 { 0.0 } else { 1.0 },
                    p_value: if query.z_len == 0 { 1.0 } else { 0.0 },
                    df: 0.0,
                    ci: None,
                })
                .collect();
            Ok(CiBatchResult { results })
        }
    }

    #[test]
    fn majority_votes_keep_the_input_skeleton_for_later_centers() {
        let ctx = ExecutionContext::for_tests(1);
        let (data, vars) = tiny_variables(5, 4);
        let frame = LaggedFrame::from_series(&data, &vars, 0, &ctx.kernel_policy).unwrap();
        let mut graph = TemporalCpdag::empty();
        let nodes: Vec<_> =
            vars.iter().map(|&v| graph.add_lagged(v, Lag::CONTEMPORANEOUS).unwrap()).collect();
        for pair in nodes.windows(2) {
            graph.insert_undirected(pair[0], pair[1]).unwrap();
        }
        let engine = PcmciEngine::new().with_ci(Arc::new(MarginalOnly)).with_constraints(
            DiscoveryConstraints {
                alpha: 0.05,
                max_cond_size: 1,
                ..DiscoveryConstraints::default()
            },
        );
        let mut state = OrientationState::default();
        let mut ws = DiscoveryWorkspace::default();
        let (delta, _) =
            orient_majority_colliders(&engine, &frame, &[], &mut graph, &mut state, &mut ws, &ctx)
                .unwrap();
        // Both original triples vote collider. The middle edge therefore has conflicting
        // conclusions; orienting the first center must not erase the second triple.
        assert_eq!(delta.conflicts, 1);
        assert_eq!(
            graph.edge_between(nodes[0], nodes[1]).unwrap().parent_child(),
            Some((nodes[0], nodes[1]))
        );
        assert_eq!(
            graph.edge_between(nodes[3], nodes[2]).unwrap().parent_child(),
            Some((nodes[3], nodes[2]))
        );
    }

    /// CI test double that always reports independence (every subset is a sepset).
    /// With candidate set `{c}` only, subsets `∅` and `{c}` both separate → majority tie.
    struct AlwaysIndependent;

    impl ConditionalIndependence for AlwaysIndependent {
        fn test_batch(
            &self,
            prepared: &PreparedCiTest,
            request: &CiBatchRequest<'_>,
            _workspace: &mut CiWorkspace,
            _ctx: &ExecutionContext,
        ) -> Result<CiBatchResult, StatsError> {
            prepared.ensure_compatible(request)?;
            let request = &prepared.bind_request(request);
            let results = request
                .queries
                .iter()
                .map(|_| CiResult { statistic: 0.0, p_value: 1.0, df: 0.0, ci: None })
                .collect();
            Ok(CiBatchResult { results })
        }
    }

    /// CI test double that always fails — forces [`majority_sep_counts`] to propagate Err.
    struct AlwaysCiError;

    impl ConditionalIndependence for AlwaysCiError {
        fn test_batch(
            &self,
            prepared: &PreparedCiTest,
            request: &CiBatchRequest<'_>,
            _workspace: &mut CiWorkspace,
            _ctx: &ExecutionContext,
        ) -> Result<CiBatchResult, StatsError> {
            prepared.ensure_compatible(request)?;
            Err(StatsError::Unsupported { message: "forced CI failure for majority vote" })
        }
    }

    #[test]
    fn majority_tie_marks_ambiguous_triple() {
        let ctx = ExecutionContext::for_tests(1);
        let (data, vars) = tiny_abc(5);
        let frame = LaggedFrame::from_series(&data, &vars, 0, &ctx.kernel_policy).unwrap();
        let (mut graph, a, c, b) = unshielded_triple();
        let engine = PcmciEngine::new().with_ci(Arc::new(AlwaysIndependent)).with_constraints(
            DiscoveryConstraints {
                alpha: 0.05,
                max_cond_size: 1,
                ..DiscoveryConstraints::default()
            },
        );
        let mut state = OrientationState::default();
        let mut ws = DiscoveryWorkspace::default();
        orient_majority_colliders(&engine, &frame, &[], &mut graph, &mut state, &mut ws, &ctx)
            .unwrap();

        assert!(state.is_ambiguous_triple(a, c, b), "majority tie must mark a—c—b ambiguous");
        assert!(graph.edge_between(a, c).unwrap().is_undirected());
        assert!(graph.edge_between(c, b).unwrap().is_undirected());

        // ContempMeekR1 must not treat the tie as a definite non-collider.
        graph.orient_undirected(a, c).unwrap();
        let mut queue = crate::orientation::OrientationQueue::new();
        queue.push(c);
        let d = ContempMeekR1.apply(&mut graph, &mut state, &mut queue).unwrap();
        assert_eq!(d.edges_changed, 0);
        assert!(graph.edge_between(c, b).unwrap().is_undirected());
    }

    #[test]
    fn majority_sep_counts_propagates_ci_error() {
        let ctx = ExecutionContext::for_tests(1);
        let (data, vars) = tiny_abc(5);
        let frame = LaggedFrame::from_series(&data, &vars, 0, &ctx.kernel_policy).unwrap();
        let (graph, a, c, b) = unshielded_triple();
        let engine = PcmciEngine::new().with_ci(Arc::new(AlwaysCiError));
        let mut ws = DiscoveryWorkspace::default();
        let vote = MajorityVote { a, b, c, max_cond: 1, alpha: 0.05 };
        let err = majority_sep_counts(
            &engine,
            &frame,
            &[],
            &graph,
            &vote,
            &mut CiMemo::default(),
            &mut ws,
            &ctx,
        )
        .expect_err("CI failure must not be swallowed as a non-vote");
        let msg = err.to_string();
        assert!(
            msg.contains("forced CI failure") || msg.contains("Internal") || msg.contains("stats"),
            "unexpected error: {msg}"
        );
    }
}
