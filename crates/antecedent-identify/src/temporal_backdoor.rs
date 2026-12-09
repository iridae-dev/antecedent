//! Temporal identification over finite unfolded graphs.
//!
//! **Pulse / single-step Sustained / single-step Dynamic:** a stationary
//! [`TemporalDag`] is unfolded to a static [`Dag`](antecedent_graph::Dag), then
//! [`BackdoorIdentifier`] runs on the treatment/outcome nodes. Single-step
//! schedules are the same contrast as a pulse at that offset; they must not
//! take the empty-`Z` general-ID path.
//!
//! **Multi-step Sustained / Dynamic:** the same unfolding covers every
//! treatment-time node; identification uses [`IdIdentifier`] (sequential /
//! g-formula). The 0.7 linear estimator still refuses those multi-step
//! schedules at estimate time.
//!
//! Finiteness and stationarity of the template become declared assumptions on the
//! result. History depth grows until ancestral closure of `{treatment, outcome}`
//! no longer touches the truncated boundary (or until `max_history_lag` / a
//! derived cap refuses certification).
//!
//! **Parent adjustment:** when that cap refuses a single-step Pulse and the
//! caller enabled [`TemporalBackdoorIdentifier::parent_adjustment_fallback`],
//! the pulse is identified by adjusting for the treatment's own parents
//! (derivation rule [`PARENT_ADJUSTMENT_RULE`]), which is valid in the unrolled
//! DAG whatever the depth of the treatment's ancestry.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::{
    Assumption, AssumptionRecord, AssumptionScope, AssumptionSource, AssumptionStatus,
    AverageEffectQuery, CausalQuery, Intervention, TemporalEffectQuery, TemporalPolicy, VariableId,
};
use antecedent_data::{TemporalIndexer, TemporalNodeKey};
use antecedent_graph::{AdmittedUnfoldedTemporalGraph, DenseNodeId, NodeRef, TemporalDag};

use crate::backdoor::BackdoorIdentifier;
use crate::error::IdentificationError;
use crate::id::{IdIdentifier, ScheduleContrast};
use crate::identifier::IdentificationWorkspace;
use crate::prepared::PreparedAdmg;
use crate::result::IdentificationResult;
pub use crate::temporal_window::{HISTORY_LIMIT_REFUSAL, LAGGED_CYCLE_REFUSAL};

/// Identifies [`TemporalEffectQuery`]s via backdoor adjustment over a finite
/// unfolding of a stationary [`TemporalDag`] template.
#[derive(Clone, Debug, Default)]
pub struct TemporalBackdoorIdentifier {
    /// Static backdoor identifier applied to the unfolded graph.
    pub inner: BackdoorIdentifier,
    /// When set, a single-step [`TemporalPolicy::Pulse`] whose unfolding
    /// cannot certify (for example an autoregressive treatment edge) is
    /// identified by adjusting for the treatment's own parents instead
    /// ([`Self::identify_pulse_by_parent_adjustment`], derivation rule
    /// [`PARENT_ADJUSTMENT_RULE`]). Off by default: callers enable it only
    /// where the graph is one fully oriented [`TemporalDag`] the analysis
    /// accepted, never for completions of a class or posterior atoms.
    pub parent_adjustment_fallback: bool,
    temporal_budget: Option<antecedent_core::TemporalBudget>,
}

/// Derivation rule id of a single-step pulse identified by adjusting for the
/// treatment's parents `pa(T[t])`.
pub const PARENT_ADJUSTMENT_RULE: &str = "temporal.parent_adjustment";

/// The [`IdentificationError::NotCertified`] message when a parent of the treatment lies beyond
/// the query's `max_history_lag`, so parent adjustment cannot stand in for the unfolded window.
pub const PARENT_BEYOND_HISTORY_LAG_REFUSAL: &str = "temporal unfolding cannot certify backdoor \
     identification, and parent adjustment cannot stand in: a parent of the treatment lies \
     beyond max_history_lag, so it is not observed within the permitted history (raise \
     max_history_lag)";

/// Backdoor identification result paired with the finite-unfolding context
/// needed to reinterpret dense adjustment-set ids as `(variable, offset)`
/// pairs.
#[derive(Clone, Debug)]
pub struct TemporalIdentificationResult {
    /// Backdoor identification result over the unfolded static DAG. Its
    /// `treatment`/`outcome`/adjustment-set ids are dense unfolded node ids,
    /// not the original template [`VariableId`]s.
    pub result: IdentificationResult,
    /// Indexer used for the finite unfolding (dense id <-> temporal key).
    pub indexer: TemporalIndexer,
    /// Unfolded DAG [`Self::indexer`] addresses. Callers read this graph
    /// instead of unfolding the template again.
    pub unfolded: AdmittedUnfoldedTemporalGraph,
    /// Temporal key of the treatment node used for identification.
    pub treatment_key: TemporalNodeKey,
    /// Temporal key of the outcome node used for identification.
    pub outcome_key: TemporalNodeKey,
    _schedule_lease: Option<Arc<antecedent_core::execution::AdmissionLease>>,
}

use crate::error::map_admission_error;
// Charge the temporary graph copy and its indexes, distinct from the retained window.
fn admit_graph_copy(
    dag: &antecedent_graph::Dag,
    budget: &mut antecedent_core::TemporalBudget,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<antecedent_core::execution::AdmissionLease, IdentificationError> {
    use crate::error::IdentificationBudget;
    let nodes = dag.node_count() as u64;
    budget.charge_work(nodes).map_err(map_temporal_error)?;
    let mut edges = 0u64;
    for i in 0..dag.node_count() {
        if ctx.cancellation.is_cancelled() {
            return Err(IdentificationError::Cancelled);
        }
        edges = edges
            .checked_add(dag.children(DenseNodeId::from_index(i)).len() as u64)
            .ok_or_else(|| IdentificationError::budget(IdentificationBudget::Steps))?;
    }
    // DAG-to-ADMG insertion may walk the existing graph once per edge.
    let work = nodes
        .checked_add(edges)
        .and_then(|n| n.checked_mul(edges.saturating_add(1)))
        .ok_or_else(|| IdentificationError::budget(IdentificationBudget::Steps))?;
    budget.charge_work(work).map_err(map_temporal_error)?;
    let bytes = nodes
        .checked_mul(512)
        .and_then(|n| edges.checked_mul(256).and_then(|e| n.checked_add(e)))
        .and_then(|n| n.checked_add(4096))
        .ok_or_else(|| IdentificationError::budget(IdentificationBudget::Memory))?;
    if bytes > budget.limits().max_bytes {
        return Err(IdentificationError::budget(IdentificationBudget::Memory));
    }
    ctx.acquire_admission(0, bytes).map_err(map_admission_error)
}
fn map_temporal_error(error: antecedent_core::TemporalMaterializationError) -> IdentificationError {
    crate::error::temporal_materialization_error(error)
}
fn map_graph_error(error: antecedent_graph::GraphError) -> IdentificationError {
    match error {
        antecedent_graph::GraphError::TemporalMaterialization(error) => map_temporal_error(error),
        other => IdentificationError::construction(other),
    }
}

impl TemporalBackdoorIdentifier {
    /// Share the caller's cancellation, admission and cumulative temporal budget.
    #[must_use]
    pub fn with_temporal_context(
        mut self,
        ctx: &antecedent_core::ExecutionContext,
        budget: &antecedent_core::TemporalBudget,
    ) -> Self {
        self.inner.config.context = Some(ctx.clone());
        self.temporal_budget = Some(budget.clone());
        self
    }

    /// Shared cumulative temporal allowance supplied to this identifier, when present.
    pub(crate) fn temporal_budget(&self) -> Option<antecedent_core::TemporalBudget> {
        self.temporal_budget.clone()
    }

    /// Create with default config.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Enable the parent-adjustment fallback for single-step pulses
    /// ([`Self::parent_adjustment_fallback`]).
    #[must_use]
    pub fn with_parent_adjustment_fallback(mut self) -> Self {
        self.parent_adjustment_fallback = true;
        self
    }

    /// Unfold `template` to a finite static DAG sized for `query`, then run
    /// backdoor identification for the treatment/outcome nodes implied by the
    /// query's temporal policy and horizon.
    ///
    /// The unfolding window starts from the policy offset, `horizon_steps`,
    /// and the template's own maximum lag, then grows one slice at a time
    /// until no ancestor of the treatment or outcome in the unfolded graph
    /// sits at the deepest slice with truncated in-template parents. At that
    /// fixed point, deeper windows cannot add backdoor paths, so the finite
    /// identification is exact. Growth is capped by the query's
    /// `max_history_lag` when set, otherwise by
    /// `variable_count * template_max_lag + |min_offset|` (which bounds
    /// simple confounder chains).
    ///
    /// # Errors
    ///
    /// Invalid query, unfolding failures, backdoor / general-ID identification
    /// errors, or [`IdentificationError::NotCertified`] when the history
    /// cap is reached while confounder ancestry still crosses the truncated
    /// boundary (a clean result cannot be certified).
    pub fn identify_temporal(
        &self,
        template: &TemporalDag,
        query: &TemporalEffectQuery,
    ) -> Result<TemporalIdentificationResult, IdentificationError> {
        self.identify_temporal_with_history(template, query, 0)
    }

    /// Reuse a common certified history when comparing completion functionals.
    #[allow(
        clippy::too_many_lines,
        reason = "identification steps and their shared state form one bounded procedure"
    )]
    pub(crate) fn identify_temporal_with_history(
        &self,
        template: &TemporalDag,
        query: &TemporalEffectQuery,
        minimum_history: u32,
    ) -> Result<TemporalIdentificationResult, IdentificationError> {
        use crate::error::IdentificationBudget;
        let default_ctx;
        let ctx = if let Some(ctx) = self.inner.config.context.as_ref() {
            ctx
        } else {
            default_ctx = antecedent_core::ExecutionContext::production_default(0);
            &default_ctx
        };
        let mut budget = self.temporal_budget.clone().unwrap_or_else(|| {
            antecedent_core::TemporalBudget::new(ctx.temporal_materialization_limits())
        });
        let validation = antecedent_core::admit_temporal_intervention_validation(
            [&query.control, &query.active],
            &mut budget,
            ctx,
        )
        .map_err(map_temporal_error)?;
        budget.charge_work(query.effect_modifiers.len() as u64).map_err(map_temporal_error)?;
        query.validate().map_err(|_| IdentificationError::UnsupportedQuery {
            message: "invalid temporal-effect query",
        })?;
        if ctx.cancellation.is_cancelled() {
            return Err(IdentificationError::Cancelled);
        }
        drop(validation);
        let treatment_at =
            query.try_treatment_offset().map_err(|_| IdentificationError::UnsupportedQuery {
                message: "TemporalPolicy::Dynamic requires a non-empty active_at schedule",
            })?;
        let outcome_at = query.outcome_offset().map_err(IdentificationError::construction)?;
        match &query.policy {
            // Multi-step schedules need sequential / g-formula. A one-step
            // Sustained or Dynamic is the same treatment-time node as a Pulse
            // and must use backdoor `Z`, not the empty-adjustment General ID
            // functional `identify_schedule_contrast` emits.
            TemporalPolicy::Sustained { from, until } if from != until => {
                let offsets = query
                    .policy
                    .active_offsets_within(&mut budget, ctx)
                    .map_err(map_temporal_error)?;
                let bytes = (offsets.len() as u64)
                    .checked_mul(1024)
                    .and_then(|n| n.checked_add(512))
                    .ok_or_else(|| IdentificationError::budget(IdentificationBudget::Memory))?;
                if bytes > budget.limits().max_bytes {
                    return Err(IdentificationError::budget(IdentificationBudget::Memory));
                }
                budget.charge_work(offsets.len() as u64).map_err(map_temporal_error)?;
                let lease = Arc::new(ctx.acquire_admission(0, bytes).map_err(map_admission_error)?);
                let mut schedule = Vec::new();
                schedule
                    .try_reserve_exact(offsets.len())
                    .map_err(|_| IdentificationError::budget(IdentificationBudget::Memory))?;
                for &offset in offsets.as_slice() {
                    if ctx.cancellation.is_cancelled() {
                        return Err(IdentificationError::Cancelled);
                    }
                    schedule.push((query.treatment, offset));
                }
                return self.identify_active_offsets(
                    template,
                    query,
                    &schedule,
                    outcome_at,
                    &mut budget,
                    ctx,
                    Some(lease),
                );
            }
            TemporalPolicy::Dynamic { active_at, .. } if active_at.len() != 1 => {
                let offsets = query
                    .policy
                    .active_offsets_within(&mut budget, ctx)
                    .map_err(map_temporal_error)?;
                let bytes = (offsets.len() as u64)
                    .checked_mul(1024)
                    .and_then(|n| n.checked_add(512))
                    .ok_or_else(|| IdentificationError::budget(IdentificationBudget::Memory))?;
                if bytes > budget.limits().max_bytes {
                    return Err(IdentificationError::budget(IdentificationBudget::Memory));
                }
                budget.charge_work(offsets.len() as u64).map_err(map_temporal_error)?;
                let lease = Arc::new(ctx.acquire_admission(0, bytes).map_err(map_admission_error)?);
                let mut schedule = Vec::new();
                schedule
                    .try_reserve_exact(offsets.len())
                    .map_err(|_| IdentificationError::budget(IdentificationBudget::Memory))?;
                for &offset in offsets.as_slice() {
                    if ctx.cancellation.is_cancelled() {
                        return Err(IdentificationError::Cancelled);
                    }
                    schedule.push((query.treatment, offset));
                }
                return self.identify_active_offsets(
                    template,
                    query,
                    &schedule,
                    outcome_at,
                    &mut budget,
                    ctx,
                    Some(lease),
                );
            }
            TemporalPolicy::Pulse { .. }
            | TemporalPolicy::Sustained { .. }
            | TemporalPolicy::Dynamic { .. } => {}
            _ => {
                return Err(IdentificationError::UnsupportedQuery {
                    message: "unsupported temporal policy for identification",
                });
            }
        }

        let min_offset = treatment_at.min(outcome_at).min(0);
        let max_offset = treatment_at.max(outcome_at).max(0);
        let horizon = u32::try_from(max_offset)
            .map_err(|_| IdentificationError::out_of_range("negative horizon"))?
            .checked_add(1)
            .ok_or_else(|| IdentificationError::out_of_range("temporal horizon overflow"))?;

        budget
            .charge_work((template.nodes().len() as u64).checked_mul(2).ok_or_else(|| {
                IdentificationError::budget(crate::error::IdentificationBudget::Steps)
            })?)
            .map_err(map_temporal_error)?;
        let variable_count = required_variable_count(template, [query.treatment, query.outcome])?;
        let max_lag = template_max_lag(template);
        let base_history = min_offset.unsigned_abs().max(max_lag).max(minimum_history);
        // The user's max_history_lag, when set, caps window growth; otherwise
        // bound simple confounder chains through every template variable.
        let chain_cap = variable_count
            .checked_mul(max_lag)
            .and_then(|n| n.checked_add(min_offset.unsigned_abs()))
            .ok_or_else(|| IdentificationError::out_of_range("temporal history cap overflow"))?;
        let history_cap = query.max_history_lag.unwrap_or(chain_cap).max(base_history);

        let treatment_key = TemporalNodeKey { variable: query.treatment, offset: treatment_at };
        let outcome_key = TemporalNodeKey { variable: query.outcome, offset: outcome_at };

        // Grow until no ancestor of {treatment, outcome} sits at the deepest
        // slice with cut template parents. The helper unfolds that window once.
        let grown = match crate::temporal_window::grow_window(
            template,
            &[treatment_key, outcome_key],
            variable_count,
            horizon,
            base_history,
            history_cap,
            chain_cap,
            ctx,
            &mut budget,
        ) {
            Ok(grown) => grown,
            Err(IdentificationError::NotCertified { message })
                if self.parent_adjustment_fallback
                    && matches!(query.policy, TemporalPolicy::Pulse { .. }) =>
            {
                return Self::parent_adjustment(template, query, Some(message), &mut budget, ctx);
            }
            Err(error) => return Err(error),
        };
        let crate::temporal_window::GrownWindow { history, unfolded, dense, _lease } = grown;
        let &[treatment_dense, outcome_dense] = dense.as_slice() else {
            return Err(IdentificationError::InvariantViolated {
                message: "temporal window growth returned a different seed count",
            });
        };

        // Unfolded DAGs are built via `Dag::with_variables`, so dense node i is labeled
        // `VariableId::from_raw(i)`. These synthetic ids are only for the unfolded graph;
        // `annotate_temporal` remaps results back to `TemporalNodeKey`s.
        let treatment_var = VariableId::from_raw(treatment_dense);
        let outcome_var = VariableId::from_raw(outcome_dense);

        let ate = AverageEffectQuery::new(
            treatment_var,
            outcome_var,
            Arc::from([]),
            retarget(&query.control, treatment_var)?,
            retarget(&query.active, treatment_var)?,
            query.target_population.clone(),
        );

        let mut identifier = self.inner.clone();
        let _history_lease = apply_history_lag_filter(
            &mut identifier.config,
            &unfolded.indexer,
            treatment_key.offset.max(outcome_key.offset),
            query.max_history_lag,
            &mut budget,
            ctx,
        )?;
        let prepared = identifier.prepare(&unfolded.dag)?;
        let mut id_ws = IdentificationWorkspace::default();
        let mut result =
            identifier.identify(&prepared, &CausalQuery::average_effect(ate), &mut id_ws)?;
        annotate_temporal(&mut result, query, treatment_key, outcome_key, history, horizon);

        Ok(TemporalIdentificationResult {
            result,
            indexer: unfolded.indexer.clone(),
            unfolded,
            treatment_key,
            outcome_key,
            _schedule_lease: None,
        })
    }

    /// Identify a single-step pulse `do(T[t] = x)` on `Y[t + h]` by adjusting
    /// for the treatment's own parents `pa(T[t])`, lagged and contemporaneous.
    ///
    /// In a temporal DAG with no latent structure, every back-door path into
    /// `T[t]` enters through a parent, and a parent is a non-collider on that
    /// path, so `pa(T[t])` blocks every back-door path; no parent is a
    /// descendant of `T[t]`. This holds in the infinite unrolled graph, so it
    /// needs no finite-window certificate and stands where unfolding cannot
    /// certify (an autoregressive treatment edge makes the treatment's ancestry
    /// unbounded). The window is sized to contain every parent, and the set is
    /// checked against the back-door criterion on that window.
    ///
    /// The result records derivation rule [`PARENT_ADJUSTMENT_RULE`] and its
    /// premises (causal sufficiency; every parent oriented and observed at its
    /// lag). The estimand method stays `temporal.backdoor.unfolded`, so the
    /// temporal linear adjustment estimator fits the declared set unchanged.
    ///
    /// # Errors
    ///
    /// [`IdentificationError::UnsupportedQuery`] for any policy other than a
    /// [`TemporalPolicy::Pulse`] (time-varying confounding makes parent
    /// adjustment insufficient for multi-step schedules), and
    /// [`IdentificationError::NotCertified`] when a parent lies beyond the
    /// query's `max_history_lag` (not available within the permitted history)
    /// or the outcome node is itself a parent of the treatment.
    pub fn identify_pulse_by_parent_adjustment(
        &self,
        template: &TemporalDag,
        query: &TemporalEffectQuery,
    ) -> Result<TemporalIdentificationResult, IdentificationError> {
        let default_ctx;
        let ctx = if let Some(ctx) = self.inner.config.context.as_ref() {
            ctx
        } else {
            default_ctx = antecedent_core::ExecutionContext::production_default(0);
            &default_ctx
        };
        let mut budget = self.temporal_budget.clone().unwrap_or_else(|| {
            antecedent_core::TemporalBudget::new(ctx.temporal_materialization_limits())
        });
        Self::parent_adjustment(template, query, None, &mut budget, ctx)
    }

    #[allow(
        clippy::too_many_lines,
        reason = "one linear identification pipeline whose stages share the prepared graph and workspace"
    )]
    fn parent_adjustment(
        template: &TemporalDag,
        query: &TemporalEffectQuery,
        unfolding_refusal: Option<&'static str>,
        budget: &mut antecedent_core::TemporalBudget,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<TemporalIdentificationResult, IdentificationError> {
        let validation = antecedent_core::admit_temporal_intervention_validation(
            [&query.control, &query.active],
            budget,
            ctx,
        )
        .map_err(map_temporal_error)?;
        budget.charge_work(query.effect_modifiers.len() as u64).map_err(map_temporal_error)?;
        query.validate().map_err(|_| IdentificationError::UnsupportedQuery {
            message: "invalid temporal-effect query",
        })?;
        drop(validation);
        if !matches!(query.policy, TemporalPolicy::Pulse { .. }) {
            return Err(IdentificationError::UnsupportedQuery {
                message: "parent adjustment identifies only a single-step Pulse; multi-step \
                          schedules need sequential (g-formula) identification",
            });
        }
        let treatment_at = query.try_treatment_offset().map_err(|_| {
            IdentificationError::UnsupportedQuery { message: "invalid pulse treatment offset" }
        })?;
        let outcome_at = query.outcome_offset().map_err(IdentificationError::construction)?;
        let min_offset = treatment_at.min(outcome_at).min(0);
        let max_offset = treatment_at.max(outcome_at).max(0);
        let horizon = u32::try_from(max_offset)
            .map_err(|_| IdentificationError::out_of_range("negative horizon"))?
            .checked_add(1)
            .ok_or_else(|| IdentificationError::out_of_range("temporal horizon overflow"))?;
        budget
            .charge_work((template.nodes().len() as u64).checked_mul(2).ok_or_else(|| {
                IdentificationError::budget(crate::error::IdentificationBudget::Steps)
            })?)
            .map_err(map_temporal_error)?;
        let variable_count = required_variable_count(template, [query.treatment, query.outcome])?;
        // Every template parent of T[treatment_at] sits at most template_max_lag
        // slices earlier, so this window contains all of pa(T).
        let history = min_offset
            .unsigned_abs()
            .checked_add(template_max_lag(template))
            .ok_or_else(|| IdentificationError::out_of_range("temporal history overflow"))?;

        let treatment_key = TemporalNodeKey { variable: query.treatment, offset: treatment_at };
        let outcome_key = TemporalNodeKey { variable: query.outcome, offset: outcome_at };
        let indexer = TemporalIndexer::new(variable_count, history, horizon)
            .map_err(IdentificationError::construction)?;
        let unfolded = template.unfold_within(indexer, budget, ctx).map_err(map_graph_error)?;
        let treatment_dense = unfolded
            .indexer
            .dense_id(treatment_key)
            .map_err(|_| IdentificationError::UnknownVariable { id: query.treatment })?;
        let outcome_dense = unfolded
            .indexer
            .dense_id(outcome_key)
            .map_err(|_| IdentificationError::UnknownVariable { id: query.outcome })?;
        let t = DenseNodeId::from_raw(treatment_dense);
        let y = DenseNodeId::from_raw(outcome_dense);

        let mut parents: Vec<DenseNodeId> = unfolded.dag.parents(t).to_vec();
        parents.sort_unstable();
        if parents.contains(&y) {
            return Err(IdentificationError::NotCertified {
                message: "parent adjustment cannot identify this pulse: the outcome node is a \
                          parent of the treatment",
            });
        }
        let reference = treatment_at.max(outcome_at);
        let mut parent_keys = Vec::with_capacity(parents.len());
        for &parent in &parents {
            let key =
                unfolded.indexer.key_of(parent.raw()).map_err(IdentificationError::construction)?;
            let lag = u32::try_from((i64::from(reference) - i64::from(key.offset)).max(0))
                .map_err(|_| IdentificationError::out_of_range("temporal parent lag overflow"))?;
            if query.max_history_lag.is_some_and(|cap| lag > cap) {
                return Err(IdentificationError::NotCertified {
                    message: PARENT_BEYOND_HISTORY_LAG_REFUSAL,
                });
            }
            parent_keys.push(key);
        }
        let _copy_lease = admit_graph_copy(&unfolded.dag, budget, ctx)?;
        let mutilated = crate::backdoor::remove_outgoing(&unfolded.dag, t)?;
        let mut dsep = antecedent_graph::DSeparationWorkspace::default();
        if !crate::backdoor::is_backdoor_adjustment(&mutilated, t, y, &parents, &mut dsep)? {
            return Err(IdentificationError::NotCertified {
                message: "the treatment's parents do not satisfy the back-door criterion on the \
                          unfolded window",
            });
        }

        let treatment_var = VariableId::from_raw(treatment_dense);
        let outcome_var = VariableId::from_raw(outcome_dense);
        let active = retarget(&query.active, treatment_var)?;
        let control = retarget(&query.control, treatment_var)?;
        let ate = AverageEffectQuery::new(
            treatment_var,
            outcome_var,
            Arc::from([]),
            control.clone(),
            active.clone(),
            query.target_population.clone(),
        );
        let active_value = crate::intervention_support::require_set_value(&active, "backdoor")?;
        let control_value = crate::intervention_support::require_set_value(&control, "backdoor")?;
        let adjustment: Vec<VariableId> =
            parents.iter().map(|parent| VariableId::from_raw(parent.raw())).collect();
        let mut arena = antecedent_expr::CausalExprArena::new();
        let functional = arena.backdoor_ate(
            treatment_var,
            outcome_var,
            &adjustment,
            active_value,
            control_value,
        );
        let estimand = crate::result::IdentifiedEstimand::backdoor(
            "backdoor.adjustment",
            Arc::from(adjustment),
            functional,
        );

        let mut assumptions = antecedent_core::AssumptionSet::new();
        assumptions.push(crate::assumptions::causal_markov(PARENT_ADJUSTMENT_RULE));
        assumptions.push(AssumptionRecord {
            assumption: Assumption::CausalSufficiency,
            source: AssumptionSource::AlgorithmDefault {
                algorithm: Arc::from(PARENT_ADJUSTMENT_RULE),
            },
            scope: AssumptionScope::Identification,
            status: AssumptionStatus::Declared,
        });
        assumptions.push(AssumptionRecord {
            assumption: Assumption::Custom {
                id: Arc::from("temporal.parent_adjustment.parents_oriented_observed"),
                description: Arc::from(
                    "every parent of the treatment, lagged and contemporaneous, is a fully \
                     oriented edge of the accepted temporal DAG and is observed at its lag",
                ),
            },
            source: AssumptionSource::AlgorithmDefault {
                algorithm: Arc::from(PARENT_ADJUSTMENT_RULE),
            },
            scope: AssumptionScope::Identification,
            status: AssumptionStatus::Declared,
        });

        let rendered: Vec<String> =
            parent_keys.iter().map(|key| format!("{}@{}", key.variable, key.offset)).collect();
        let mut derivation = crate::result::DerivationTrace::default();
        derivation.push(
            PARENT_ADJUSTMENT_RULE,
            match unfolding_refusal {
                Some(refusal) => format!(
                    "unfolding could not certify ({refusal}); Z = pa(treatment) = \
                     {{{}}} blocks every back-door path in the unrolled temporal DAG",
                    rendered.join(", ")
                ),
                None => format!(
                    "Z = pa(treatment) = {{{}}} blocks every back-door path in the unrolled \
                     temporal DAG",
                    rendered.join(", ")
                ),
            },
        );
        derivation.push("backdoor.adjustment_set", format!("|Z|={}", parents.len()));

        let mut result = IdentificationResult::identified(
            CausalQuery::average_effect(ate),
            vec![estimand],
            arena,
            derivation,
            assumptions,
            crate::result::IdentificationPerformanceRecord {
                candidates_examined: 1,
                sets_returned: 1,
            },
        );
        annotate_temporal(&mut result, query, treatment_key, outcome_key, history, horizon);
        Ok(TemporalIdentificationResult {
            result,
            indexer: unfolded.indexer.clone(),
            unfolded,
            treatment_key,
            outcome_key,
            _schedule_lease: None,
        })
    }

    /// Identify a joint schedule of `(variable, offset, level)` treatment nodes.
    ///
    /// `level` is the hard `Set` value the caller actually requested at that
    /// step (`None` for a Soft/shift step, which carries no fixed value).
    /// Used by multi-step Sustained / Dynamic and by multi-step / joint Sequence
    /// overlays. The identifier remains `temporal.backdoor.unfolded`.
    ///
    /// When every `Set` step requests the same level, the active side of the
    /// emitted contrast is that requested level, not a fabricated 0-vs-1 pair.
    ///
    /// A per-node dose schedule (different `Set` levels at different offsets)
    /// is certified too. Whether a hard-intervention schedule is identified in
    /// a DAG, and the shape of its g-formula, do not depend on the assigned
    /// values, so the certificate is structural: it is computed at the
    /// level-free reference literal (see `resolve_schedule_active_level`) and
    /// its derivation records `temporal.schedule.level_free` with every node's
    /// own requested level. The contrast literal is then a reference, not a
    /// requested dose; estimators read each node's level from its own overlay,
    /// never from the certificate.
    ///
    /// # Errors
    ///
    /// The usual unfolding / identification failures.
    pub fn identify_temporal_schedule(
        &self,
        template: &TemporalDag,
        outcome: VariableId,
        outcome_at: i32,
        schedule: &[(VariableId, i32, Option<f64>)],
        max_history_lag: Option<u32>,
        target_population: antecedent_core::TargetPopulation,
    ) -> Result<TemporalIdentificationResult, IdentificationError> {
        use crate::error::IdentificationBudget;
        let default_ctx;
        let ctx = if let Some(ctx) = self.inner.config.context.as_ref() {
            ctx
        } else {
            default_ctx = antecedent_core::ExecutionContext::production_default(0);
            &default_ctx
        };
        let mut budget = self.temporal_budget.clone().unwrap_or_else(|| {
            antecedent_core::TemporalBudget::new(ctx.temporal_materialization_limits())
        });
        if ctx.cancellation.is_cancelled() {
            return Err(IdentificationError::Cancelled);
        }
        if schedule.is_empty() {
            return Err(IdentificationError::EmptyTreatmentSchedule);
        }
        let count = schedule.len() as u64;
        budget.charge_offsets(count).map_err(map_temporal_error)?;
        let work = count
            .checked_mul(count)
            .and_then(|v| count.checked_mul(16).and_then(|w| v.checked_add(w)))
            .ok_or_else(|| IdentificationError::budget(IdentificationBudget::Steps))?;
        budget.charge_work(work).map_err(map_temporal_error)?;
        let bytes = count
            .checked_mul(1024)
            .and_then(|n| n.checked_add(4096))
            .ok_or_else(|| IdentificationError::budget(IdentificationBudget::Memory))?;
        if bytes > budget.limits().max_bytes {
            return Err(IdentificationError::budget(IdentificationBudget::Memory));
        }
        let lease = Arc::new(ctx.acquire_admission(0, bytes).map_err(map_admission_error)?);
        let (treatment, _, _) = schedule[0];
        let offsets: Vec<i32> = {
            let mut offsets: Vec<i32> = schedule.iter().map(|&(_, offset, _)| offset).collect();
            offsets.sort_unstable();
            offsets.dedup();
            offsets
        };
        let same_var = schedule.iter().all(|(variable, _, _)| *variable == treatment);
        let contiguous = same_var
            && offsets.len() > 1
            && offsets.windows(2).all(|w| w[0].checked_add(1) == Some(w[1]));
        let policy = if contiguous {
            TemporalPolicy::sustained(offsets[0], *offsets.last().expect("non-empty"))
        } else if offsets.len() == 1 {
            TemporalPolicy::pulse(offsets[0])
        } else {
            TemporalPolicy::dynamic(antecedent_core::DynamicRuleId::from_raw(0), offsets)
        };
        let (active_level, per_node) = resolve_schedule_active_level(schedule);
        let query = TemporalEffectQuery {
            treatment,
            outcome,
            policy,
            control: Intervention::set(treatment, antecedent_core::Value::f64(0.0)),
            active: Intervention::set(treatment, antecedent_core::Value::f64(active_level)),
            horizon_steps: u32::try_from(i64::from(outcome_at) + 1).map_err(|_| {
                IdentificationError::out_of_range("outcome offset does not fit horizon")
            })?,
            max_history_lag,
            target_population,
            effect_modifiers: std::sync::Arc::from([]),
        };
        query.validate().map_err(|_| IdentificationError::UnsupportedQuery {
            message: "invalid temporal schedule query",
        })?;
        let schedule_pairs: Vec<(VariableId, i32)> =
            schedule.iter().map(|&(variable, offset, _)| (variable, offset)).collect();
        let mut identified = self.identify_active_offsets(
            template,
            &query,
            &schedule_pairs,
            outcome_at,
            &mut budget,
            ctx,
            Some(lease),
        )?;
        if per_node {
            let levels: Vec<String> = schedule
                .iter()
                .map(|&(variable, offset, level)| match level {
                    Some(value) => format!("{variable}@{offset}={value}"),
                    None => format!("{variable}@{offset}=unset"),
                })
                .collect();
            identified.result.derivation.push(
                "temporal.schedule.level_free",
                format!(
                    "per-node dose schedule [{}]: hard-set schedule identification is \
                     level-free, so this certificate is structural; its contrast literal \
                     {active_level} is a reference, not a requested level",
                    levels.join(", ")
                ),
            );
        }
        Ok(identified)
    }

    /// Multi-time-point interventions (sustained windows or dynamic schedules):
    /// unfold, then identify via general ID (sequential / g-formula).
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "identification steps and their shared state form one bounded procedure"
    )]
    #[allow(
        clippy::unused_self,
        reason = "preserves the procedure and its established call structure"
    )]
    fn identify_active_offsets(
        &self,
        template: &TemporalDag,
        query: &TemporalEffectQuery,
        schedule: &[(VariableId, i32)],
        outcome_at: i32,
        budget: &mut antecedent_core::TemporalBudget,
        ctx: &antecedent_core::ExecutionContext,
        schedule_lease: Option<Arc<antecedent_core::execution::AdmissionLease>>,
    ) -> Result<TemporalIdentificationResult, IdentificationError> {
        if schedule.is_empty() {
            return Err(IdentificationError::EmptyTreatmentSchedule);
        }
        let from = schedule.iter().map(|&(_, offset)| offset).min().expect("non-empty");
        let until = schedule.iter().map(|&(_, offset)| offset).max().expect("non-empty");
        let min_offset = from.min(outcome_at).min(0);
        let max_offset = until.max(outcome_at).max(0);
        let horizon = u32::try_from(max_offset)
            .map_err(|_| IdentificationError::out_of_range("negative horizon"))?
            .checked_add(1)
            .ok_or_else(|| IdentificationError::out_of_range("temporal horizon overflow"))?;

        let mut variables = vec![query.treatment, query.outcome];
        variables.extend(schedule.iter().map(|&(variable, _)| variable));
        budget
            .charge_work((template.nodes().len() as u64).checked_mul(2).ok_or_else(|| {
                IdentificationError::budget(crate::error::IdentificationBudget::Steps)
            })?)
            .map_err(map_temporal_error)?;
        let variable_count = required_variable_count(template, variables)?;
        let max_lag = template_max_lag(template);
        let base_history = min_offset.unsigned_abs().max(max_lag);
        let chain_cap = variable_count
            .checked_mul(max_lag)
            .and_then(|n| n.checked_add(min_offset.unsigned_abs()))
            .ok_or_else(|| IdentificationError::out_of_range("temporal history cap overflow"))?;
        let history_cap = query.max_history_lag.unwrap_or(chain_cap).max(base_history);

        let treatment_key = TemporalNodeKey { variable: query.treatment, offset: from };
        let outcome_key = TemporalNodeKey { variable: query.outcome, offset: outcome_at };
        let mut seeds = Vec::with_capacity(schedule.len() + 1);
        for &(variable, offset) in schedule {
            seeds.push(TemporalNodeKey { variable, offset });
        }
        seeds.push(outcome_key);
        let grown = crate::temporal_window::grow_window(
            template,
            &seeds,
            variable_count,
            horizon,
            base_history,
            history_cap,
            chain_cap,
            ctx,
            budget,
        )?;
        let crate::temporal_window::GrownWindow { history, unfolded, dense, _lease } = grown;
        let Some((&outcome_dense, treatment_nodes)) = dense.split_last() else {
            return Err(IdentificationError::EmptyTreatmentSchedule);
        };
        if treatment_nodes.is_empty() {
            return Err(IdentificationError::EmptyTreatmentSchedule);
        }

        // Both sides of the temporal contrast, not just the active level: the
        // historical path applied only `active` to every treatment-time node
        // and relabeled the one-sided interventional distribution as the
        // temporal *effect* — a contrast the emitted functional never encoded.
        let active = match &query.active {
            Intervention::Set { value, .. } => value.clone(),
            _ => {
                return Err(IdentificationError::unsupported(
                    "multi-time temporal ID requires Set interventions",
                ));
            }
        };
        let control = match &query.control {
            Intervention::Set { value, .. } => value.clone(),
            _ => {
                return Err(IdentificationError::unsupported(
                    "multi-time temporal ID requires Set interventions on both contrast sides",
                ));
            }
        };
        let schedule: Vec<VariableId> =
            treatment_nodes.iter().map(|&d| VariableId::from_raw(d)).collect();
        let outcome_var = VariableId::from_raw(outcome_dense);

        let _copy_lease = admit_graph_copy(&unfolded.dag, budget, ctx)?;
        let prepared = PreparedAdmg::from_dag(&unfolded.dag)?;
        let id = IdIdentifier::new();
        let mut ws = IdentificationWorkspace::default();
        let mut result = id.identify_schedule_contrast(
            &prepared,
            outcome_var,
            &ScheduleContrast {
                schedule: &schedule,
                active_level: &active,
                control_level: &control,
            },
            CausalQuery::TemporalEffect(query.clone()),
            &mut ws,
        )?;
        result.derivation.push(
            "temporal.schedule",
            format!(
                "sequential / g-formula contrast on unfolded window history={history} \
                 schedule={schedule:?} ({} treatment nodes, both contrast levels)",
                treatment_nodes.len()
            ),
        );
        annotate_temporal(&mut result, query, treatment_key, outcome_key, history, horizon);
        if let Some(lease) = &schedule_lease {
            result.retain_temporal_lease(Arc::clone(lease));
        }
        Ok(TemporalIdentificationResult {
            result,
            indexer: unfolded.indexer.clone(),
            unfolded,
            treatment_key,
            outcome_key,
            _schedule_lease: schedule_lease,
        })
    }
}

/// The literal `Set` level to bake into every node of a joint schedule, and
/// whether the schedule is a per-node dose schedule.
///
/// `IdIdentifier::identify_schedule_contrast` assigns one `active_level` to
/// every schedule node (`assign_for` in `id.rs`). When every `Some` level the
/// schedule carries agrees, that requested level is the literal. A step with
/// `level = None` (a Soft/shift overlay) supplies no fixed value and is not
/// counted: the estimator downstream reads the overlay's own shift, never this
/// certificate's literal.
///
/// A schedule with no `Set` step, or with different `Set` levels at different
/// offsets (a per-node dose schedule), takes the `1.0` reference level:
/// identifiability of a hard-intervention schedule in a DAG, and its
/// g-formula, are level-free, so the reference certifies the schedule's
/// structure without standing in for any node's dose. The returned flag is
/// `true` for a per-node schedule, so the caller records that its certificate
/// is level-free instead of letting the reference read as a requested dose.
fn resolve_schedule_active_level(schedule: &[(VariableId, i32, Option<f64>)]) -> (f64, bool) {
    let mut distinct: Vec<f64> = Vec::new();
    for &(_, _, level) in schedule {
        if let Some(value) = level
            && !distinct.contains(&value)
        {
            distinct.push(value);
        }
    }
    match distinct.as_slice() {
        [] => (1.0, false),
        [only] => (*only, false),
        _ => (1.0, true),
    }
}

pub(crate) fn template_max_lag(template: &TemporalDag) -> u32 {
    template
        .nodes()
        .iter()
        .filter_map(|n| match n {
            NodeRef::Lagged { lag, .. } => Some(lag.raw()),
            _ => None,
        })
        .max()
        .unwrap_or(0)
}

/// Populate [`AdjustmentSearchConfig`] history-lag filter from an unfolded indexer.
///
/// Lag for dense node `i` is `max(0, reference_offset - node.offset)`. When
/// `max_history_lag` is set, covariates older than that many steps are excluded
/// from static backdoor enumeration on the unfolded DAG.
///
/// `offset` is the node's signed absolute temporal position (more negative = further past,
/// `reference_offset` = contemporaneous with the query); `lag` is the derived non-negative
/// "steps into the past relative to `reference_offset`". Any node with `key.offset >
/// reference_offset` — i.e. one that sits in the *future* relative to the reference point —
/// produces a negative `reference_offset - key.offset` that `.max(0)` collapses to `lag = 0`.
/// Since `max_history_lag` only excludes lags *greater* than the cap, such a node is
/// indistinguishable from a genuinely-contemporaneous (`lag = 0`) one and can never be
/// excluded by the history cap, no matter how far "in the future" it actually sits. This is
/// not a backdoor-criterion bug — Pearl's criterion is graph-theoretic and does not require Z
/// to (temporally) precede X — but callers relying on `max_history_lag` to bound *all*
/// covariates by recency should be aware that future-offset covariates are never subject to
/// this cap.
fn apply_history_lag_filter(
    config: &mut crate::backdoor::AdjustmentSearchConfig,
    indexer: &TemporalIndexer,
    reference_offset: i32,
    max_history_lag: Option<u32>,
    budget: &mut antecedent_core::TemporalBudget,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<antecedent_core::execution::AdmissionLease, IdentificationError> {
    let count = indexer.dense_len() as u64;
    budget.charge_work(count).map_err(map_temporal_error)?;
    let bytes = count
        .checked_mul(64)
        .and_then(|n| n.checked_add(512))
        .ok_or_else(|| IdentificationError::budget(crate::error::IdentificationBudget::Memory))?;
    if bytes > budget.limits().max_bytes {
        return Err(IdentificationError::budget(crate::error::IdentificationBudget::Memory));
    }
    let lease = ctx.acquire_admission(0, bytes).map_err(map_admission_error)?;
    config.max_history_lag = max_history_lag;
    let mut lags = Vec::with_capacity(indexer.dense_len());
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the indexer addresses its dense nodes with u32 keys, so its length fits u32"
    )]
    let dense_len = indexer.dense_len() as u32;
    for dense in 0..dense_len {
        if ctx.cancellation.is_cancelled() {
            return Err(IdentificationError::Cancelled);
        }
        let Ok(key) = indexer.key_of(dense) else {
            continue;
        };
        let lag = u32::try_from((i64::from(reference_offset) - i64::from(key.offset)).max(0))
            .map_err(|_| IdentificationError::out_of_range("temporal history lag overflow"))?;
        lags.push((VariableId::from_raw(dense), lag));
    }
    config.history_lags = Arc::from(lags);
    Ok(lease)
}

pub(crate) fn required_variable_count(
    template: &TemporalDag,
    variables: impl IntoIterator<Item = VariableId>,
) -> Result<u32, IdentificationError> {
    let mut max_id = 0;
    for variable in variables {
        max_id = max_id.max(variable.raw());
    }
    for node in template.nodes() {
        if let NodeRef::Lagged { variable, .. } = node {
            max_id = max_id.max(variable.raw());
        }
    }
    max_id
        .checked_add(1)
        .ok_or_else(|| IdentificationError::out_of_range("temporal variable count exceeds u32"))
}

pub(crate) fn retarget(
    intervention: &Intervention,
    variable: VariableId,
) -> Result<Intervention, IdentificationError> {
    match intervention {
        Intervention::Set { value, .. } => Ok(Intervention::set(variable, value.clone())),
        _ => Err(IdentificationError::UnsupportedQuery {
            message: "temporal backdoor requires Set interventions",
        }),
    }
}

pub(crate) fn annotate_temporal(
    result: &mut IdentificationResult,
    query: &TemporalEffectQuery,
    treatment_key: TemporalNodeKey,
    outcome_key: TemporalNodeKey,
    history: u32,
    horizon: u32,
) {
    result.required_assumptions.push(AssumptionRecord {
        assumption: Assumption::Stationarity,
        source: AssumptionSource::AlgorithmDefault {
            algorithm: Arc::from("temporal.backdoor.unfolded"),
        },
        scope: AssumptionScope::Identification,
        status: AssumptionStatus::Declared,
    });
    let treatment = query.treatment;
    let outcome = query.outcome;
    let t_offset = treatment_key.offset;
    let o_offset = outcome_key.offset;
    result.derivation.push(
        "temporal.unfold",
        format!(
            "finite window history={history} horizon={horizon}; \
             treatment={treatment}@{t_offset} outcome={outcome}@{o_offset}"
        ),
    );
    for e in &mut result.estimands {
        e.method = Arc::from("temporal.backdoor.unfolded");
    }
}

#[cfg(test)]
mod tests {
    use antecedent_core::Lag;

    use super::*;
    use crate::result::IdentificationStatus;

    #[test]
    fn chain_identifies_with_empty_adjustment() {
        // Template: X_{t-1} -> Y_t (no confounding).
        let mut template = TemporalDag::empty();
        let x = template.add_lagged(VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
        let y = template.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
        template.insert_directed(x, y).unwrap();

        let query =
            TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0)
                .with_policy(TemporalPolicy::pulse(-1))
                .with_horizon_steps(1);

        let identifier = TemporalBackdoorIdentifier::new();
        let temporal_result = identifier.identify_temporal(&template, &query).unwrap();
        assert_eq!(
            temporal_result.result.status,
            IdentificationStatus::NonparametricallyIdentified
        );
        assert!(temporal_result.result.estimands[0].adjustment_set.is_empty());
        assert!(
            temporal_result
                .result
                .required_assumptions
                .entries
                .iter()
                .any(|a| a.assumption == Assumption::Stationarity)
        );
    }

    #[test]
    fn autoregressive_ancestry_refusal_names_the_lagged_cycle() {
        // Template: X_{t-1} -> X_t, X_{t-1} -> Y_t. The treatment's ancestry is
        // an unbounded autoregressive chain, so no window certifies it and the
        // refusal must not advise a max_history_lag that cannot help.
        let mut template = TemporalDag::empty();
        let x_lag = template.add_lagged(VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
        let x_now = template.add_lagged(VariableId::from_raw(0), Lag::CONTEMPORANEOUS).unwrap();
        let y = template.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
        template.insert_directed(x_lag, x_now).unwrap();
        template.insert_directed(x_lag, y).unwrap();

        let query =
            TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0)
                .with_policy(TemporalPolicy::pulse(-1))
                .with_horizon_steps(1);
        for query in [query.clone(), query.with_max_history_lag(Some(50))] {
            let Err(IdentificationError::NotCertified { message }) =
                TemporalBackdoorIdentifier::new().identify_temporal(&template, &query)
            else {
                panic!("an autoregressive treatment chain must not certify");
            };
            assert!(message.contains("lagged cycle"), "{message}");
            assert!(message.contains("history cap"), "{message}");
            assert!(!message.contains("max_history_lag"), "{message}");
        }
    }

    /// A lag-two autoregressive treatment `X@2 -> X@0` has unbounded ancestry exactly as the
    /// lag-one chain does, for every query offset and at every window depth. The boundary
    /// test must therefore look at any ancestor whose template parent falls outside the
    /// window, not only at ancestors sitting on the deepest slice: at an odd depth the lag-two
    /// ancestors land one slice above the boundary and would otherwise certify a window whose
    /// ancestry is cut.
    #[test]
    fn enormous_sustained_schedule_refuses_before_expansion() {
        let mut graph = TemporalDag::empty();
        let x = VariableId::from_raw(0);
        let y = VariableId::from_raw(1);
        graph.add_lagged(x, antecedent_core::Lag::CONTEMPORANEOUS).unwrap();
        graph.add_lagged(y, antecedent_core::Lag::CONTEMPORANEOUS).unwrap();
        let mut query = TemporalEffectQuery::pulse(x, y, 1.0);
        query.policy = TemporalPolicy::sustained(i32::MIN, i32::MAX);
        assert!(matches!(
            TemporalBackdoorIdentifier::new().identify_temporal(&graph, &query),
            Err(IdentificationError::Budget { .. })
        ));
    }

    #[test]
    fn temporal_window_observes_the_backdoor_execution_context() {
        let mut template = TemporalDag::empty();
        let x = template.add_lagged(VariableId::from_raw(0), Lag::CONTEMPORANEOUS).unwrap();
        let y = template.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
        template.insert_directed(x, y).unwrap();
        let query =
            TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0);
        let ctx = antecedent_core::ExecutionContext::for_tests(1);
        ctx.cancellation.cancel();
        let mut identifier = TemporalBackdoorIdentifier::new();
        identifier.inner.config.context = Some(ctx);
        assert!(matches!(
            identifier.identify_temporal(&template, &query),
            Err(IdentificationError::Cancelled)
        ));
    }

    #[test]
    fn lag_two_autoregressive_ancestry_never_certifies() {
        let mut template = TemporalDag::empty();
        let x_lag = template.add_lagged(VariableId::from_raw(0), Lag::from_raw(2)).unwrap();
        let x_now = template.add_lagged(VariableId::from_raw(0), Lag::CONTEMPORANEOUS).unwrap();
        let y = template.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
        template.insert_directed(x_lag, x_now).unwrap();
        template.insert_directed(x_now, y).unwrap();
        for offset in [0, -1] {
            let query =
                TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0)
                    .with_policy(TemporalPolicy::pulse(offset))
                    .with_horizon_steps(1);
            let outcome = TemporalBackdoorIdentifier::new().identify_temporal(&template, &query);
            let Err(IdentificationError::NotCertified { message }) = outcome else {
                panic!("pulse({offset}) on a lag-two autoregressive chain must not certify");
            };
            assert!(message.contains("lagged cycle"), "{message}");
        }
    }

    /// Whatever the lags of the template, a window that is certified holds the complete
    /// ancestry of the treatment and outcome: every ancestor of either node in the unfolded
    /// DAG has as many parents as its variable has template parents. The count is taken from
    /// the template edges, not from the code that decides certification. Random templates
    /// with lags up to three and several variables must produce both certified and refused
    /// queries, so the property cannot hold vacuously.
    #[test]
    fn certified_windows_hold_every_ancestor_with_all_its_template_parents() {
        use std::collections::HashMap;

        use antecedent_graph::{BitSet, GraphWorkspace};

        let mut state = 0xD1B5_4A32_D192_ED03u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let (mut certified, mut refused) = (0, 0);
        for trial in 0..400 {
            let mut template = TemporalDag::empty();
            let mut nodes: HashMap<(u32, u32), antecedent_graph::DenseNodeId> = HashMap::new();
            let mut node = |template: &mut TemporalDag, var: u32, lag: u32| {
                *nodes.entry((var, lag)).or_insert_with(|| {
                    template.add_lagged(VariableId::from_raw(var), Lag::from_raw(lag)).unwrap()
                })
            };
            // Template parents (variable, lag) of each lag-0 node, deduplicated.
            let mut template_parents: Vec<Vec<(u32, u32)>> = vec![Vec::new(); 3];
            for var in 0..3u32 {
                node(&mut template, var, 0);
            }
            for child in 0..3u32 {
                for parent in 0..3u32 {
                    for lag in 0..=3u32 {
                        if lag == 0 && parent >= child {
                            continue;
                        }
                        if next() % 100 >= 14 {
                            continue;
                        }
                        let from = node(&mut template, parent, lag);
                        let to = node(&mut template, child, 0);
                        template.insert_directed(from, to).unwrap();
                        template_parents[child as usize].push((parent, lag));
                    }
                }
            }
            let query =
                TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(2), 1.0)
                    .with_policy(TemporalPolicy::pulse(-((next() % 3) as i32)))
                    .with_horizon_steps(1);
            let outcome = TemporalBackdoorIdentifier::new().identify_temporal(&template, &query);
            let identified = match outcome {
                Ok(identified) => identified,
                Err(IdentificationError::NotCertified { .. }) => {
                    refused += 1;
                    continue;
                }
                Err(_) => continue,
            };
            certified += 1;
            let dag = &identified.unfolded.dag;
            let seeds: Vec<antecedent_graph::DenseNodeId> =
                [identified.treatment_key, identified.outcome_key]
                    .iter()
                    .map(|key| {
                        antecedent_graph::DenseNodeId::from_raw(
                            identified.indexer.dense_id(*key).unwrap(),
                        )
                    })
                    .collect();
            let mut ancestors = BitSet::with_len(dag.node_count());
            dag.ancestors_of(&seeds, &mut ancestors, &mut GraphWorkspace::default());
            for i in 0..dag.node_count() {
                let id = antecedent_graph::DenseNodeId::from_index(i);
                if !ancestors.contains(id) {
                    continue;
                }
                let key = identified.indexer.key_of(id.raw()).unwrap();
                assert_eq!(
                    dag.parents(id).len(),
                    template_parents[key.variable.raw() as usize].len(),
                    "trial {trial}: ancestor {key:?} lost parents to the window"
                );
            }
        }
        assert!(certified >= 60, "only {certified} certified templates");
        assert!(refused >= 60, "only {refused} refused templates");
    }

    /// `T@1 -> T@0` (autoregressive), `Z@1 -> T@0`, `Z@2 -> Y@0`, `T@1 -> Y@0`,
    /// with variables `T = 0`, `Y = 1`, `Z = 2`. For the pulse on `T[-1]` and
    /// `Y[0]`, `Z[-2]` confounds, and the treatment's ancestry is unbounded.
    fn autoregressive_confounded_template() -> TemporalDag {
        let mut template = TemporalDag::empty();
        let t_lag = template.add_lagged(VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
        let t_now = template.add_lagged(VariableId::from_raw(0), Lag::CONTEMPORANEOUS).unwrap();
        let y = template.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
        let z_lag = template.add_lagged(VariableId::from_raw(2), Lag::from_raw(1)).unwrap();
        let z_lag2 = template.add_lagged(VariableId::from_raw(2), Lag::from_raw(2)).unwrap();
        template.insert_directed(t_lag, t_now).unwrap();
        template.insert_directed(z_lag, t_now).unwrap();
        template.insert_directed(z_lag2, y).unwrap();
        template.insert_directed(t_lag, y).unwrap();
        template
    }

    fn lag_one_pulse() -> TemporalEffectQuery {
        TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0)
            .with_policy(TemporalPolicy::pulse(-1))
            .with_horizon_steps(1)
    }

    fn adjustment_keys(identified: &TemporalIdentificationResult) -> Vec<(u32, i32)> {
        let mut keys: Vec<(u32, i32)> = identified.result.estimands[0]
            .adjustment_set
            .iter()
            .map(|dense| {
                let key = identified.indexer.key_of(dense.raw()).unwrap();
                (key.variable.raw(), key.offset)
            })
            .collect();
        keys.sort_unstable();
        keys
    }

    #[test]
    fn autoregressive_pulse_is_identified_by_parent_adjustment() {
        let template = autoregressive_confounded_template();
        let query = lag_one_pulse();
        assert!(matches!(
            TemporalBackdoorIdentifier::new().identify_temporal(&template, &query),
            Err(IdentificationError::NotCertified { .. })
        ));

        let identified = TemporalBackdoorIdentifier::new()
            .with_parent_adjustment_fallback()
            .identify_temporal(&template, &query)
            .expect("parent adjustment identifies the single-step pulse");
        let result = &identified.result;
        assert_eq!(result.status, IdentificationStatus::NonparametricallyIdentified);
        assert_eq!(result.estimands.len(), 1);
        assert_eq!(result.estimands[0].method.as_ref(), "temporal.backdoor.unfolded");
        // pa(T[-1]) = {T[-2], Z[-2]}.
        assert_eq!(adjustment_keys(&identified), [(0, -2), (2, -2)]);
        let rules: Vec<&str> = result.derivation.steps.iter().map(|s| s.rule.as_ref()).collect();
        assert!(rules.contains(&PARENT_ADJUSTMENT_RULE), "{rules:?}");
        assert!(!rules.contains(&"backdoor.criterion"), "{rules:?}");
        let step =
            result.derivation.steps.iter().find(|s| s.rule.as_ref() == PARENT_ADJUSTMENT_RULE);
        assert!(step.unwrap().detail.contains("lagged cycle"));
        assert!(
            result
                .required_assumptions
                .entries
                .iter()
                .any(|record| matches!(record.assumption, Assumption::CausalSufficiency))
        );
        assert!(result.required_assumptions.entries.iter().any(|record| matches!(
            &record.assumption,
            Assumption::Custom { id, .. }
                if id.as_ref() == "temporal.parent_adjustment.parents_oriented_observed"
        )));
    }

    #[test]
    fn parent_adjustment_refuses_a_parent_beyond_max_history_lag() {
        let template = autoregressive_confounded_template();
        // Both parents sit two slices before the outcome; a one-slice cap does
        // not observe them.
        let query = lag_one_pulse().with_max_history_lag(Some(1));
        let Err(IdentificationError::NotCertified { message }) = TemporalBackdoorIdentifier::new()
            .with_parent_adjustment_fallback()
            .identify_temporal(&template, &query)
        else {
            panic!("a parent outside the permitted history must not be adjusted for");
        };
        assert!(message.contains("beyond max_history_lag"), "{message}");
        // At the parents' own depth the same query identifies.
        TemporalBackdoorIdentifier::new()
            .with_parent_adjustment_fallback()
            .identify_temporal(&template, &lag_one_pulse().with_max_history_lag(Some(2)))
            .expect("parents inside the cap");
    }

    #[test]
    fn parent_adjustment_does_not_reach_multi_step_schedules() {
        let template = autoregressive_confounded_template();
        let sustained = TemporalEffectQuery::sustained(
            VariableId::from_raw(0),
            VariableId::from_raw(1),
            -2,
            1.0,
        )
        .with_policy(TemporalPolicy::sustained(-2, -1))
        .with_horizon_steps(1);
        let identifier = TemporalBackdoorIdentifier::new().with_parent_adjustment_fallback();
        assert!(matches!(
            identifier.identify_temporal(&template, &sustained),
            Err(IdentificationError::NotCertified { .. })
        ));
        assert!(matches!(
            identifier.identify_pulse_by_parent_adjustment(&template, &sustained),
            Err(IdentificationError::UnsupportedQuery { .. })
        ));
        // A single-step Sustained is not a Pulse query and keeps the refusal.
        let single = TemporalEffectQuery::sustained(
            VariableId::from_raw(0),
            VariableId::from_raw(1),
            -1,
            1.0,
        )
        .with_policy(TemporalPolicy::sustained(-1, -1))
        .with_horizon_steps(1);
        assert!(matches!(
            identifier.identify_temporal(&template, &single),
            Err(IdentificationError::NotCertified { .. })
        ));
    }

    #[test]
    fn parent_adjustment_on_a_certifiable_graph_names_the_parents() {
        // Z_{t-1} -> X_t, X_{t-1} -> Y_t, Z_{t-2} -> Y_t: unfolding certifies,
        // and the direct parent-adjustment derivation adjusts pa(X[-1]) = {Z[-2]}.
        let mut template = TemporalDag::empty();
        let z1 = template.add_lagged(VariableId::from_raw(2), Lag::from_raw(1)).unwrap();
        let z2 = template.add_lagged(VariableId::from_raw(2), Lag::from_raw(2)).unwrap();
        let x1 = template.add_lagged(VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
        let x0 = template.add_lagged(VariableId::from_raw(0), Lag::CONTEMPORANEOUS).unwrap();
        let y = template.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
        template.insert_directed(z1, x0).unwrap();
        template.insert_directed(x1, y).unwrap();
        template.insert_directed(z2, y).unwrap();
        let identifier = TemporalBackdoorIdentifier::new().with_parent_adjustment_fallback();
        let unfolded = identifier.identify_temporal(&template, &lag_one_pulse()).unwrap();
        let rules: Vec<&str> =
            unfolded.result.derivation.steps.iter().map(|s| s.rule.as_ref()).collect();
        assert!(!rules.contains(&PARENT_ADJUSTMENT_RULE), "unfolding certified: {rules:?}");
        let parents =
            identifier.identify_pulse_by_parent_adjustment(&template, &lag_one_pulse()).unwrap();
        assert_eq!(adjustment_keys(&parents), [(2, -2)]);
    }

    #[test]
    fn caller_history_cap_below_the_chain_bound_names_max_history_lag() {
        // Template: W_{t-1} -> Z_t, Z_{t-1} -> X_t, X_{t-1} -> Y_t. The chain is
        // finite (three slices deep) and certifies under the default cap; a
        // caller cap of one slice stops growth early, and only then is raising
        // max_history_lag the remedy.
        let mut template = TemporalDag::empty();
        let w = template.add_lagged(VariableId::from_raw(3), Lag::from_raw(1)).unwrap();
        let z_lag = template.add_lagged(VariableId::from_raw(2), Lag::from_raw(1)).unwrap();
        let z_now = template.add_lagged(VariableId::from_raw(2), Lag::CONTEMPORANEOUS).unwrap();
        let x_lag = template.add_lagged(VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
        let x_now = template.add_lagged(VariableId::from_raw(0), Lag::CONTEMPORANEOUS).unwrap();
        let y = template.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
        template.insert_directed(w, z_now).unwrap();
        template.insert_directed(z_lag, x_now).unwrap();
        template.insert_directed(x_lag, y).unwrap();

        let query =
            TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0)
                .with_policy(TemporalPolicy::pulse(-1))
                .with_horizon_steps(1);
        let identifier = TemporalBackdoorIdentifier::new();
        identifier.identify_temporal(&template, &query).expect("finite chain certifies");
        let Err(IdentificationError::NotCertified { message }) =
            identifier.identify_temporal(&template, &query.with_max_history_lag(Some(1)))
        else {
            panic!("a one-slice cap must stop growth before the chain ends");
        };
        assert!(message.contains("raise max_history_lag"), "{message}");
        assert!(!message.contains("lagged cycle"), "{message}");
    }

    #[test]
    fn confounded_chain_requires_lagged_confounder() {
        // Template: Z_{t-1} -> X_{t-1}, Z_{t-1} -> Y_t, X_{t-1} -> Y_t.
        let mut template = TemporalDag::empty();
        let z = template.add_lagged(VariableId::from_raw(2), Lag::from_raw(1)).unwrap();
        let x = template.add_lagged(VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
        let y = template.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
        template.insert_directed(z, x).unwrap();
        template.insert_directed(z, y).unwrap();
        template.insert_directed(x, y).unwrap();

        let query =
            TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0)
                .with_policy(TemporalPolicy::pulse(-1))
                .with_horizon_steps(1);

        let identifier = TemporalBackdoorIdentifier::new();
        let temporal_result = identifier.identify_temporal(&template, &query).unwrap();
        assert_eq!(
            temporal_result.result.status,
            IdentificationStatus::NonparametricallyIdentified
        );
        let z_key = TemporalNodeKey { variable: VariableId::from_raw(2), offset: -1 };
        let z_dense = temporal_result.indexer.dense_id(z_key).unwrap();
        assert_eq!(
            temporal_result.result.estimands[0].adjustment_set.as_ref(),
            &[VariableId::from_raw(z_dense)]
        );
    }

    #[test]
    fn single_step_sustained_and_dynamic_reuse_pulse_backdoor_set() {
        // Same confounded template as above. Supported single-step Sustained
        // (and a one-offset Dynamic) must not relabel General ID as
        // temporal.backdoor.unfolded with Z = ∅.
        let mut template = TemporalDag::empty();
        let z = template.add_lagged(VariableId::from_raw(2), Lag::from_raw(1)).unwrap();
        let x = template.add_lagged(VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
        let y = template.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
        template.insert_directed(z, x).unwrap();
        template.insert_directed(z, y).unwrap();
        template.insert_directed(x, y).unwrap();

        let pulse =
            TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0)
                .with_policy(TemporalPolicy::pulse(-1))
                .with_horizon_steps(1);
        let sustained = pulse.clone().with_policy(TemporalPolicy::sustained(-1, -1));
        let dynamic = pulse.clone().with_policy(TemporalPolicy::dynamic(
            antecedent_core::DynamicRuleId::from_raw(0),
            [-1],
        ));

        let identifier = TemporalBackdoorIdentifier::new();
        let pulse_id = identifier.identify_temporal(&template, &pulse).unwrap();
        let z_key = TemporalNodeKey { variable: VariableId::from_raw(2), offset: -1 };
        let z_dense = VariableId::from_raw(pulse_id.indexer.dense_id(z_key).unwrap());
        assert_eq!(pulse_id.result.estimands[0].adjustment_set.as_ref(), &[z_dense]);

        for query in [&sustained, &dynamic] {
            let got = identifier.identify_temporal(&template, query).unwrap();
            assert_eq!(got.result.estimands[0].adjustment_set.as_ref(), &[z_dense]);
            assert_eq!(got.result.estimands[0].method.as_ref(), "temporal.backdoor.unfolded");
        }
    }

    /// Template with all lag-1 edges `B->A`, `A->T`, `B->C`, `C->Y`: the true
    /// backdoor path `T_0 <- A_{-1} <- B_{-2} -> C_{-1} -> Y_0` needs history
    /// 2, one more than the template's single-edge max lag.
    fn deep_confounder_template() -> TemporalDag {
        let mut template = TemporalDag::empty();
        let t_var = VariableId::from_raw(0);
        let y_var = VariableId::from_raw(1);
        let a_var = VariableId::from_raw(2);
        let b_var = VariableId::from_raw(3);
        let c_var = VariableId::from_raw(4);
        let a_lag = template.add_lagged(a_var, Lag::from_raw(1)).unwrap();
        let b_lag = template.add_lagged(b_var, Lag::from_raw(1)).unwrap();
        let c_lag = template.add_lagged(c_var, Lag::from_raw(1)).unwrap();
        let a_now = template.add_lagged(a_var, Lag::CONTEMPORANEOUS).unwrap();
        let c_now = template.add_lagged(c_var, Lag::CONTEMPORANEOUS).unwrap();
        let t_now = template.add_lagged(t_var, Lag::CONTEMPORANEOUS).unwrap();
        let y_now = template.add_lagged(y_var, Lag::CONTEMPORANEOUS).unwrap();
        template.insert_directed(b_lag, a_now).unwrap();
        template.insert_directed(a_lag, t_now).unwrap();
        template.insert_directed(b_lag, c_now).unwrap();
        template.insert_directed(c_lag, y_now).unwrap();
        template
    }

    #[test]
    fn deep_confounder_chain_grows_window_and_adjusts() {
        let template = deep_confounder_template();
        let query =
            TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0);

        let identifier = TemporalBackdoorIdentifier::new();
        let temporal_result = identifier.identify_temporal(&template, &query).unwrap();
        assert_eq!(
            temporal_result.result.status,
            IdentificationStatus::NonparametricallyIdentified
        );
        // The window must have grown to history 2 to expose B_{-2}.
        assert!(
            temporal_result.result.derivation.steps.iter().any(|s| s.detail.contains("history=2"))
        );
        // The confounding must not vanish: no empty adjustment set, and the
        // minimal blockers are exactly A_{-1}, B_{-2}, and C_{-1}.
        assert!(!temporal_result.result.estimands.is_empty());
        let dense = |var: u32, offset: i32| {
            let key = TemporalNodeKey { variable: VariableId::from_raw(var), offset };
            VariableId::from_raw(temporal_result.indexer.dense_id(key).unwrap())
        };
        let expected = [vec![dense(2, -1)], vec![dense(3, -2)], vec![dense(4, -1)]];
        for estimand in &temporal_result.result.estimands {
            assert!(!estimand.adjustment_set.is_empty());
            assert!(expected.iter().any(|e| e.as_slice() == estimand.adjustment_set.as_ref()));
        }
    }

    #[test]
    fn deep_confounder_chain_refuses_at_capped_history() {
        let template = deep_confounder_template();
        let query =
            TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0)
                .with_max_history_lag(Some(1));

        let identifier = TemporalBackdoorIdentifier::new();
        assert!(matches!(
            identifier.identify_temporal(&template, &query),
            Err(IdentificationError::NotCertified { .. })
        ));
    }

    #[test]
    fn sustained_policy_identifies_on_simple_chain() {
        let mut template = TemporalDag::empty();
        let x = template.add_lagged(VariableId::from_raw(0), Lag::CONTEMPORANEOUS).unwrap();
        let y = template.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
        template.insert_directed(x, y).unwrap();
        // Multi-step window: sequential / g-formula path (`temporal.schedule`).
        // Single-step Sustained is covered by
        // `single_step_sustained_and_dynamic_reuse_pulse_backdoor_set`.
        let query = TemporalEffectQuery::sustained(
            VariableId::from_raw(0),
            VariableId::from_raw(1),
            1,
            1.0,
        );
        let identifier = TemporalBackdoorIdentifier::new();
        let res = identifier.identify_temporal(&template, &query).unwrap();
        assert_eq!(res.result.status, IdentificationStatus::NonparametricallyIdentified);
        assert!(res.result.derivation.steps.iter().any(|s| s.rule.as_ref() == "temporal.schedule"));
    }

    /// Regression: the sustained/dynamic path identified only the *active*
    /// level and relabeled the one-sided distribution as a temporal effect.
    /// The functional must be the two-sided contrast: evaluated on a provider
    /// with E[Y|do(T=1)] = 0.9 and E[Y|do(T=0)] = 0.2 it returns 0.7 — the
    /// pre-fix emission had no contrast (and no expectation) to evaluate.
    #[test]
    fn sustained_contrast_encodes_both_levels_numerically() {
        use antecedent_core::Value;
        use antecedent_expr::{
            Assignment, DomainRef, EmpiricalTableProvider, EvalContext, FactorSpec,
            InterventionAssignment,
        };

        let mut template = TemporalDag::empty();
        let x = template.add_lagged(VariableId::from_raw(0), Lag::CONTEMPORANEOUS).unwrap();
        let y = template.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
        template.insert_directed(x, y).unwrap();
        let query = TemporalEffectQuery::sustained(
            VariableId::from_raw(0),
            VariableId::from_raw(1),
            1,
            1.0,
        );
        let identifier = TemporalBackdoorIdentifier::new();
        let res = identifier.identify_temporal(&template, &query).unwrap();
        assert_eq!(res.result.status, IdentificationStatus::NonparametricallyIdentified);
        assert!(
            res.result
                .derivation
                .steps
                .iter()
                .any(|s| s.detail.as_ref().contains("both contrast levels")),
            "derivation must record the two-sided schedule contrast"
        );

        // Synthetic unfolded ids for T@0 and the outcome node.
        let t0 = VariableId::from_raw(
            res.indexer
                .dense_id(TemporalNodeKey { variable: VariableId::from_raw(0), offset: 0 })
                .unwrap(),
        );
        let y_out = VariableId::from_raw(res.indexer.dense_id(res.outcome_key).unwrap());

        let mut p = EmpiricalTableProvider::new();
        p.set_domain(t0, [Value::f64(0.0), Value::f64(1.0)]);
        p.set_domain(y_out, [Value::f64(0.0), Value::f64(1.0)]);
        for (tlev, p_y1) in [(1.0, 0.9), (0.0, 0.2)] {
            let interv = [InterventionAssignment { variable: t0, value: Value::f64(tlev) }];
            for (yval, prob) in [(1.0, p_y1), (0.0, 1.0 - p_y1)] {
                let spec = FactorSpec {
                    variables: &[y_out],
                    conditioned_on: &[t0],
                    intervention: &interv,
                    domain: DomainRef::Interventional,
                    population: "",
                    regime: None,
                };
                let assign =
                    Assignment::from_pairs([(y_out, Value::f64(yval)), (t0, Value::f64(tlev))]);
                p.insert_probability(&spec, &assign, prob).unwrap();
            }
        }
        let est = res.result.estimands.first().expect("schedule estimand");
        let ate = res
            .result
            .arena
            .compile(est.functional)
            .unwrap()
            .evaluate(&res.result.arena, &p, &EvalContext::default())
            .unwrap();
        assert!(
            (ate - 0.7).abs() < 1e-12,
            "sustained contrast must encode both levels: got {ate}, expected 0.7"
        );
    }

    #[test]
    fn dynamic_policy_identifies_like_schedule() {
        use antecedent_core::{DynamicRuleId, TemporalPolicy};
        let mut template = TemporalDag::empty();
        let x = template.add_lagged(VariableId::from_raw(0), Lag::CONTEMPORANEOUS).unwrap();
        let y = template.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
        template.insert_directed(x, y).unwrap();
        let query =
            TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0)
                .with_policy(TemporalPolicy::dynamic(DynamicRuleId::from_raw(1), [0, 1]));
        let identifier = TemporalBackdoorIdentifier::new();
        let res = identifier.identify_temporal(&template, &query).unwrap();
        assert_eq!(res.result.status, IdentificationStatus::NonparametricallyIdentified);
        assert!(res.result.derivation.steps.iter().any(|s| s.rule.as_ref() == "temporal.schedule"));
    }

    #[test]
    fn dynamic_schedule_grows_for_every_treatment_offset() {
        use antecedent_core::{DynamicRuleId, TemporalPolicy};
        // offsets[0] is the *later* time; the deep chain is into T_0. Checking only
        // treatment_nodes[0] would under-grow; the full schedule must still hit history=2.
        let template = deep_confounder_template();
        let query =
            TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0)
                .with_policy(TemporalPolicy::dynamic(DynamicRuleId::from_raw(1), [1, 0]));
        let identifier = TemporalBackdoorIdentifier::new();
        let temporal_result = identifier.identify_temporal(&template, &query).unwrap();
        assert_eq!(
            temporal_result.result.status,
            IdentificationStatus::NonparametricallyIdentified
        );
        assert!(
            temporal_result.result.derivation.steps.iter().any(|s| s.detail.contains("history=2")),
            "multi-time ID must grow for every treatment offset, not only offsets[0]"
        );
    }

    #[test]
    fn dynamic_schedule_refuses_at_capped_history() {
        use antecedent_core::{DynamicRuleId, TemporalPolicy};
        let template = deep_confounder_template();
        let query =
            TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0)
                .with_policy(TemporalPolicy::dynamic(DynamicRuleId::from_raw(1), [1, 0]))
                .with_max_history_lag(Some(1));
        let identifier = TemporalBackdoorIdentifier::new();
        assert!(matches!(
            identifier.identify_temporal(&template, &query),
            Err(IdentificationError::NotCertified { .. })
        ));
    }

    /// A joint schedule sustained at a non-0/1 dose must be certified as a
    /// contrast against *that* dose, not against a fabricated 1.0. Before the
    /// fix, `identify_temporal_schedule` hard-coded `active = 1.0` regardless
    /// of the level every schedule step actually requested.
    #[test]
    fn schedule_identifies_the_requested_dose_not_a_fabricated_one() {
        let mut template = TemporalDag::empty();
        let x = template.add_lagged(VariableId::from_raw(0), Lag::CONTEMPORANEOUS).unwrap();
        let y = template.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
        template.insert_directed(x, y).unwrap();

        let schedule =
            [(VariableId::from_raw(0), -1, Some(2.5)), (VariableId::from_raw(0), 0, Some(2.5))];
        let identifier = TemporalBackdoorIdentifier::new();
        let identified = identifier
            .identify_temporal_schedule(
                &template,
                VariableId::from_raw(1),
                0,
                &schedule,
                None,
                antecedent_core::TargetPopulation::AllObserved,
            )
            .unwrap();
        let CausalQuery::TemporalEffect(recorded) = &identified.result.query else {
            panic!("schedule contrast must record a TemporalEffectQuery");
        };
        assert_eq!(
            recorded.active,
            Intervention::set(VariableId::from_raw(0), antecedent_core::Value::f64(2.5)),
            "the certified active arm must be the dose the schedule actually requested"
        );
        assert_eq!(
            recorded.control,
            Intervention::set(VariableId::from_raw(0), antecedent_core::Value::f64(0.0))
        );
    }

    /// A schedule that requests two different `Set` levels at different
    /// offsets (a per-node dose schedule) is identified: hard-set schedule
    /// identification is level-free. Its certificate must say so rather than
    /// present either node's dose (or the reference literal) as the requested
    /// level of every node.
    #[test]
    fn schedule_certifies_a_per_node_dose_schedule_as_level_free() {
        let mut template = TemporalDag::empty();
        let x = template.add_lagged(VariableId::from_raw(0), Lag::CONTEMPORANEOUS).unwrap();
        let y = template.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
        template.insert_directed(x, y).unwrap();

        let schedule =
            [(VariableId::from_raw(0), -1, Some(2.0)), (VariableId::from_raw(0), 0, Some(5.0))];
        let identifier = TemporalBackdoorIdentifier::new();
        let identified = identifier
            .identify_temporal_schedule(
                &template,
                VariableId::from_raw(1),
                0,
                &schedule,
                None,
                antecedent_core::TargetPopulation::AllObserved,
            )
            .unwrap();
        assert_eq!(identified.result.status, IdentificationStatus::NonparametricallyIdentified);
        assert!(!identified.result.estimands.is_empty());
        let CausalQuery::TemporalEffect(recorded) = &identified.result.query else {
            panic!("schedule contrast must record a TemporalEffectQuery");
        };
        for requested in [2.0, 5.0] {
            assert_ne!(
                recorded.active,
                Intervention::set(VariableId::from_raw(0), antecedent_core::Value::f64(requested)),
                "a per-node schedule must not certify one node's dose as every node's"
            );
        }
        let level_free = identified
            .result
            .derivation
            .steps
            .iter()
            .find(|step| step.rule.as_ref() == "temporal.schedule.level_free")
            .expect("a per-node schedule's certificate records that it is level-free");
        assert!(level_free.detail.contains("=2") && level_free.detail.contains("=5"));
    }

    /// A schedule whose `Set` steps agree is not marked level-free: its
    /// contrast literal is the requested dose.
    #[test]
    fn uniform_dose_schedule_is_not_marked_level_free() {
        let mut template = TemporalDag::empty();
        let x = template.add_lagged(VariableId::from_raw(0), Lag::CONTEMPORANEOUS).unwrap();
        let y = template.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
        template.insert_directed(x, y).unwrap();

        let schedule =
            [(VariableId::from_raw(0), -1, Some(2.5)), (VariableId::from_raw(0), 0, None)];
        let identified = TemporalBackdoorIdentifier::new()
            .identify_temporal_schedule(
                &template,
                VariableId::from_raw(1),
                0,
                &schedule,
                None,
                antecedent_core::TargetPopulation::AllObserved,
            )
            .unwrap();
        assert!(
            !identified
                .result
                .derivation
                .steps
                .iter()
                .any(|step| step.rule.as_ref() == "temporal.schedule.level_free")
        );
    }
}
