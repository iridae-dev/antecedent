//! One static and one temporal selective-discovery adapter.
//!
//! An adapter retains the last successful run: its declared stage inputs, the data identity,
//! the statistics it computed and its outcome. A new request is planned against that state
//! ([`DiscoveryPlan`]) and then executed as a *candidate*; the retained state is replaced
//! only when the candidate completes.
//!
//! # What is reused, exactly
//!
//! * A request whose every stage identity equals the retained one is served from the
//!   retained outcome: no statistic is computed and no search runs.
//! * Otherwise the discovery algorithm runs again, in full, on a test that answers a request
//!   from a retained statistic when (and only when) the request is at an identical input
//!   coordinate. The saved work is the statistics. The search and orientation procedures are
//!   re-executed; a change of threshold, multiplicity control, background knowledge, search
//!   limits or orientation settings therefore reruns decisions and the adaptive test
//!   schedule over the retained statistics, and a change of anything the statistics depend
//!   on (data, test, seed, kernel policy, variable order, mask, lag-frame depth) retains
//!   none.
//! * New data invalidates the statistics: the candidate starts from an empty store. A
//!   previous graph is never used as the start of a search; there is no incremental
//!   discovery here.
//!
//! The reused result matches a fresh selective run because every retained statistic is the
//! value the test returned for exactly that coordinate. A native unwrapped run may use a
//! covariance-session optimization and is not covered by this bitwise claim. Retaining the *skeleton state*
//! between runs is not offered: the algorithms interleave orientation with the final search
//! passes and expose no resumable state, so that stage is a unsupported route.
//!
//! # Score-based search
//!
//! Local-score caches are internal to a score-based run and bound to one data fingerprint.
//! No score route is delivered; [`WorkUnits::score_evaluations`] is zero by construction.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::ExecutionContext;
use antecedent_data::{TabularData, TimeSeriesData};

use crate::engine::DiscoveryWorkspace;
use crate::error::DiscoveryError;
use crate::fci::Fci;
use crate::pc::Pc;
use crate::pcmci::Pcmci;
use crate::pcmci_plus::PcmciPlus;
use crate::static_skeleton::FixedSeparation;

use super::contract::{
    StaticAlgorithm, StaticDiscoveryContract, TemporalAlgorithm, TemporalDiscoveryContract,
    inputs_contract_identity,
};
use super::identity::{DataIdentity, Digest, static_data_identity, temporal_data_identity};
use super::outcome::{DiscoveryOutcome, NativeResult};
use super::portable::PortableDiscoveryState;
use super::refusal::{SelectiveDiscoveryError, invalid};
use super::scope::ScopedDiscoveryContract;
use super::stages::{DiscoveryPlan, DiscoveryStage, StageInputs};
use super::store::{SelectiveCi, SelectiveLimits, StatisticStore};
use super::work::{WorkUnits, observe_orientation};

fn statistics_invalid(detail: &'static str, remedy: impl Into<String>) -> SelectiveDiscoveryError {
    SelectiveDiscoveryError::refused(
        antecedent_core::reason_code!("discovery_statistics_invalid"),
        detail,
        remedy,
    )
}

/// What one request did.
#[derive(Clone, Debug)]
pub struct SelectiveRunReport {
    /// Per-stage reuse decisions made before execution.
    pub plan: DiscoveryPlan,
    /// Work observed at the algorithm boundaries during this request.
    pub work: WorkUnits,
    /// Whether the result identity differs from the previously retained result.
    pub outcome_changed: bool,
    /// Statistics retained after the request.
    pub retained_statistics: usize,
}

#[derive(Clone)]
struct LiveState {
    inputs: StageInputs,
    data: DataIdentity,
    contract_identity: Digest,
    store: Arc<StatisticStore>,
    outcome: DiscoveryOutcome,
    work: WorkUnits,
}

struct Prepared {
    inputs: StageInputs,
    data: DataIdentity,
    contract_identity: Digest,
    test: Arc<dyn antecedent_stats::ConditionalIndependenceTest + Send + Sync>,
    ci_identity: String,
}

fn ensure_seed(expected: u64, ctx: &ExecutionContext) -> Result<(), SelectiveDiscoveryError> {
    if ctx.rng.master_seed() == expected {
        Ok(())
    } else {
        Err(invalid(
            antecedent_core::reason_details::selective_discovery::RNG_MISMATCH,
            "the execution context's master seed differs from the seed frozen in the contract; \
             build the context from the contract's seed or change the contract",
        ))
    }
}

fn counts_of(native: &NativeResult) -> (u64, u64) {
    let (consumed, passes) = match native {
        NativeResult::StaticCpdag(r) => (r.performance.ci_tests, r.iterations.len()),
        NativeResult::StaticPag(r) => (r.performance.ci_tests, r.iterations.len()),
        NativeResult::TemporalDag(r) => (r.performance.ci_tests, r.iterations.len()),
        NativeResult::TemporalCpdag(r) => (r.performance.ci_tests, r.iterations.len()),
    };
    (consumed, passes as u64)
}

fn map_failure(store: &StatisticStore, error: DiscoveryError) -> SelectiveDiscoveryError {
    if store.replay_missed() {
        statistics_invalid(
            antecedent_core::reason_details::selective_discovery::REPLAY_MISS,
            "the retained statistics do not cover a test this contract requests; resume needs \
             the receipts of a run of this exact contract on this data",
        )
    } else {
        SelectiveDiscoveryError::Discovery(error)
    }
}

fn work_between(
    before: super::store::StoreCounters,
    store: &StatisticStore,
    outcome: &DiscoveryOutcome,
    orientation: super::work::OrientationWork,
) -> WorkUnits {
    let after = store.counters();
    let (consumed, passes) = counts_of(&outcome.native);
    WorkUnits {
        ci_tests_attempted: after.attempted - before.attempted,
        ci_tests_completed: after.completed - before.completed,
        ci_tests_reused: after.reused - before.reused,
        ci_tests_consumed: consumed,
        search_passes: passes,
        orientation_runs: orientation.fixed_point_runs,
        orientation_rounds: orientation.rounds,
        orientations_applied: orientation.orientations_applied,
        score_evaluations: 0,
        algorithm_executions: 1,
    }
}

/// Plan, execute as a candidate, and return the new live state without publishing it.
fn execute_candidate(
    live: Option<&LiveState>,
    prepared: Prepared,
    limits: &SelectiveLimits,
    execute: impl FnOnce(Arc<SelectiveCi>) -> Result<DiscoveryOutcome, DiscoveryError>,
) -> Result<(Option<LiveState>, SelectiveRunReport), SelectiveDiscoveryError> {
    let plan = DiscoveryPlan::between(live.map(|l| &l.inputs), &prepared.inputs);
    if let Some(live) = live.filter(|_| plan.is_pure_reuse()) {
        let report = SelectiveRunReport {
            plan,
            work: WorkUnits::default(),
            outcome_changed: false,
            retained_statistics: live.store.len(),
        };
        return Ok((None, report));
    }
    let statistics_reused = plan.decision(DiscoveryStage::Statistics).is_reused();
    let store = match live {
        Some(live) if statistics_reused => Arc::new(live.store.fork()),
        _ => Arc::new(StatisticStore::with_capacity(limits.store_capacity)),
    };
    let ci = Arc::new(SelectiveCi::new(
        prepared.test,
        Arc::clone(&store),
        prepared.ci_identity.as_str(),
    ));
    let before = store.counters();
    let (executed, orientation) = observe_orientation(|| execute(ci));
    let outcome = executed.map_err(|error| map_failure(&store, error))?;
    let work = work_between(before, &store, &outcome, orientation);
    let outcome_changed = live.is_none_or(|l| l.outcome.result_identity != outcome.result_identity);
    let report =
        SelectiveRunReport { plan, work, outcome_changed, retained_statistics: store.len() };
    let state = LiveState {
        inputs: prepared.inputs,
        data: prepared.data,
        contract_identity: prepared.contract_identity,
        store,
        outcome,
        work,
    };
    Ok((Some(state), report))
}

fn export(
    live: &LiveState,
    limits: &SelectiveLimits,
) -> Result<PortableDiscoveryState, SelectiveDiscoveryError> {
    PortableDiscoveryState::from_live(
        &live.inputs,
        &live.data,
        live.contract_identity,
        &live.store,
        &live.outcome,
        live.work,
        limits,
    )
}

fn execute_static(
    contract: &StaticDiscoveryContract,
    data: &TabularData,
    ci: Arc<SelectiveCi>,
    ctx: &ExecutionContext,
) -> Result<DiscoveryOutcome, DiscoveryError> {
    execute_static_with(contract, &[], data, ci, ctx)
}

fn execute_static_with(
    contract: &StaticDiscoveryContract,
    fixed_separations: &[FixedSeparation],
    data: &TabularData,
    ci: Arc<SelectiveCi>,
    ctx: &ExecutionContext,
) -> Result<DiscoveryOutcome, DiscoveryError> {
    let mut workspace = DiscoveryWorkspace::default();
    match contract.algorithm {
        StaticAlgorithm::Pc => {
            let pc = Pc::new()
                .with_constraints(contract.constraints.clone())
                .with_fdr_adjustment(contract.fdr)
                .with_ci(ci);
            pc.run_with_fixed_separations(
                data,
                &contract.variables,
                &mut workspace,
                ctx,
                fixed_separations,
            )
            .map(|r| DiscoveryOutcome::from_static_cpdag(&r))
        }
        StaticAlgorithm::Fci => {
            let mut fci = Fci::new()
                .with_constraints(contract.constraints.clone())
                .with_fdr_adjustment(contract.fdr)
                .with_ci(ci);
            fci.pds_max_nodes = contract.possible_d_sep_max_nodes;
            fci.discriminating_path_budget = contract.discriminating_path_budget;
            fci.run_with_fixed_separations(
                data,
                &contract.variables,
                &mut workspace,
                ctx,
                fixed_separations,
            )
            .map(|r| DiscoveryOutcome::from_static_pag(&r))
        }
    }
}

fn execute_temporal(
    contract: &TemporalDiscoveryContract,
    data: &TimeSeriesData,
    ci: Arc<SelectiveCi>,
    ctx: &ExecutionContext,
) -> Result<DiscoveryOutcome, DiscoveryError> {
    let mut workspace = DiscoveryWorkspace::default();
    match contract.algorithm {
        TemporalAlgorithm::Pcmci => {
            let alg = Pcmci::new()
                .with_constraints(contract.constraints.clone())
                .with_fdr_adjustment(contract.fdr)
                .with_ci(ci);
            alg.run_kernel(data, &contract.variables, &mut workspace, ctx)
                .map(|r| DiscoveryOutcome::from_temporal_dag(&r))
        }
        TemporalAlgorithm::PcmciPlus => {
            let alg = PcmciPlus::new()
                .with_constraints(contract.constraints.clone())
                .with_fdr_adjustment(contract.fdr)
                .with_ci(ci);
            alg.run_kernel(data, &contract.variables, &mut workspace, ctx)
                .map(|r| DiscoveryOutcome::from_temporal_cpdag(&r))
        }
    }
}

fn prepare_static(
    contract: &StaticDiscoveryContract,
    data: &TabularData,
    ctx: &ExecutionContext,
) -> Result<Prepared, SelectiveDiscoveryError> {
    contract.validate()?;
    ensure_seed(contract.rng_seed, ctx)?;
    let identity = static_data_identity(data, &contract.variables)?;
    let inputs = contract.stage_inputs(&identity, ctx.kernel_policy)?;
    let (test, ci_identity) = contract.ci_test.resolve()?;
    let contract_identity = inputs_contract_identity(&inputs);
    Ok(Prepared { inputs, data: identity, contract_identity, test, ci_identity })
}

fn prepare_temporal(
    contract: &TemporalDiscoveryContract,
    data: &TimeSeriesData,
    ctx: &ExecutionContext,
) -> Result<Prepared, SelectiveDiscoveryError> {
    contract.validate()?;
    ensure_seed(contract.rng_seed, ctx)?;
    let identity = temporal_data_identity(data, &contract.variables)?;
    let inputs = contract.stage_inputs(&identity, ctx.kernel_policy)?;
    let (test, ci_identity) = contract.ci_test.resolve()?;
    let contract_identity = inputs_contract_identity(&inputs);
    Ok(Prepared { inputs, data: identity, contract_identity, test, ci_identity })
}

/// Verify a portable state against the inputs of a request and replay it.
fn resume_candidate(
    prepared: Prepared,
    state: &PortableDiscoveryState,
    limits: &SelectiveLimits,
    execute: impl FnOnce(Arc<SelectiveCi>) -> Result<DiscoveryOutcome, DiscoveryError>,
) -> Result<(LiveState, SelectiveRunReport), SelectiveDiscoveryError> {
    state.verify_binding(&prepared.inputs, &prepared.data, limits.max_portable_receipts)?;
    let replay = Arc::new(StatisticStore::replay_only_within(
        &state.receipts,
        limits.max_portable_receipts,
    )?);
    let ci = Arc::new(SelectiveCi::new(
        Arc::clone(&prepared.test),
        Arc::clone(&replay),
        prepared.ci_identity.as_str(),
    ));
    let before = replay.counters();
    let (executed, orientation) = observe_orientation(|| execute(ci));
    let outcome = executed.map_err(|error| map_failure(&replay, error))?;
    let work = work_between(before, &replay, &outcome, orientation);
    state.verify_replayed(&outcome, work)?;
    let live_store = Arc::new(StatisticStore::seeded_within(&replay.consumed_receipts(), limits)?);
    let plan = DiscoveryPlan::between(Some(&prepared.inputs), &prepared.inputs);
    let report = SelectiveRunReport {
        plan,
        work,
        outcome_changed: false,
        retained_statistics: live_store.len(),
    };
    let live = LiveState {
        inputs: prepared.inputs,
        data: prepared.data,
        contract_identity: prepared.contract_identity,
        store: live_store,
        outcome,
        work: state.work,
    };
    Ok((live, report))
}

/// The static selective-discovery adapter (PC and FCI over a table).
#[derive(Default)]
pub struct StaticSelectiveDiscovery {
    live: Option<LiveState>,
    limits: SelectiveLimits,
}

impl std::fmt::Debug for StaticSelectiveDiscovery {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StaticSelectiveDiscovery")
            .field("has_state", &self.live.is_some())
            .finish_non_exhaustive()
    }
}

impl StaticSelectiveDiscovery {
    /// An adapter with no retained state.
    #[must_use]
    pub const fn new() -> Self {
        Self { live: None, limits: SelectiveLimits::DEFAULT }
    }

    /// An adapter with no retained state whose store capacity and portable-state receipt
    /// bound are `limits` instead of [`SelectiveLimits::DEFAULT`].
    #[must_use]
    pub const fn with_limits(limits: SelectiveLimits) -> Self {
        Self { live: None, limits }
    }

    // Candidate population runs share the immutable current state. Changed runs fork
    // the store before executing, so a failed candidate cannot mutate this adapter.
    pub(crate) fn fork_candidate(&self) -> Self {
        Self { live: self.live.clone(), limits: self.limits }
    }

    /// The bounds this adapter retains and exports under.
    #[must_use]
    pub const fn limits(&self) -> &SelectiveLimits {
        &self.limits
    }

    /// What `run` would reuse for this request, without executing anything.
    ///
    /// # Errors
    ///
    /// A contract or data the run would refuse.
    pub fn plan(
        &self,
        contract: &StaticDiscoveryContract,
        data: &TabularData,
        ctx: &ExecutionContext,
    ) -> Result<DiscoveryPlan, SelectiveDiscoveryError> {
        let prepared = prepare_static(contract, data, ctx)?;
        Ok(DiscoveryPlan::between(self.live.as_ref().map(|l| &l.inputs), &prepared.inputs))
    }

    /// Discover on `data` under `contract`, reusing statistics where the plan allows.
    ///
    /// A refusal, an algorithm failure or a cancellation leaves the previously retained
    /// state, outcome and identities exactly as they were.
    ///
    /// # Errors
    ///
    /// A refused contract, a context whose seed is not the contract's, or an algorithm
    /// failure (data, test, graph, resource or cancellation).
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled DiscoverStatic route, which runs this kernel function with the same inputs"
    )]
    pub fn run(
        &mut self,
        contract: &StaticDiscoveryContract,
        data: &TabularData,
        ctx: &ExecutionContext,
    ) -> Result<SelectiveRunReport, SelectiveDiscoveryError> {
        self.run_kernel(contract, data, ctx)
    }

    #[doc(hidden)]
    pub fn run_kernel(
        &mut self,
        contract: &StaticDiscoveryContract,
        data: &TabularData,
        ctx: &ExecutionContext,
    ) -> Result<SelectiveRunReport, SelectiveDiscoveryError> {
        let prepared = prepare_static(contract, data, ctx)?;
        let (state, report) =
            execute_candidate(self.live.as_ref(), prepared, &self.limits, |ci| {
                execute_static(contract, data, ci, ctx)
            })?;
        if let Some(state) = state {
            self.live = Some(state);
        }
        Ok(report)
    }

    /// The retained outcome.
    #[must_use]
    pub fn outcome(&self) -> Option<&DiscoveryOutcome> {
        self.live.as_ref().map(|l| &l.outcome)
    }

    /// The retained stage inputs.
    #[must_use]
    pub fn inputs(&self) -> Option<&StageInputs> {
        self.live.as_ref().map(|l| &l.inputs)
    }

    /// The retained data identity.
    #[must_use]
    pub fn data_identity(&self) -> Option<&DataIdentity> {
        self.live.as_ref().map(|l| &l.data)
    }

    /// Statistics currently retained.
    #[must_use]
    pub fn retained_statistics(&self) -> usize {
        self.live.as_ref().map_or(0, |l| l.store.len())
    }

    /// Export the retained run as a portable state: configuration and stage identities,
    /// statistic receipts and the graph and result identities. The state carries no raw
    /// data.
    ///
    /// # Errors
    ///
    /// Nothing retained, or more statistics than a portable state carries.
    pub fn export_state(&self) -> Result<PortableDiscoveryState, SelectiveDiscoveryError> {
        let live = self.live.as_ref().ok_or_else(|| {
            invalid(
                antecedent_core::reason_details::selective_discovery::NOTHING_RETAINED,
                "run discovery before exporting its state",
            )
        })?;
        export(live, &self.limits)
    }

    /// Resume from a portable state: replay retained statistics, recomputing missing queries only
    /// to verify that they are untestable.
    ///
    /// Resuming needs the raw data. Receipts alone cannot be validated, because a statistic
    /// is bound to the content it was computed from, and absent data is refused rather than
    /// trusted. Nothing is computed: a statistic the state does not hold is a refusal, and
    /// the replayed result must have the identity the state recorded.
    ///
    /// # Errors
    ///
    /// Missing raw data, data or configuration that differ from the state's, an invalid or
    /// incomplete receipt set, or a replay that does not reproduce the recorded result.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled DiscoverStatic route, which runs this kernel function with the same inputs"
    )]
    pub fn resume(
        contract: &StaticDiscoveryContract,
        data: Option<&TabularData>,
        state: &PortableDiscoveryState,
        ctx: &ExecutionContext,
    ) -> Result<(Self, SelectiveRunReport), SelectiveDiscoveryError> {
        Self::resume_kernel(contract, data, state, ctx)
    }

    #[doc(hidden)]
    pub fn resume_kernel(
        contract: &StaticDiscoveryContract,
        data: Option<&TabularData>,
        state: &PortableDiscoveryState,
        ctx: &ExecutionContext,
    ) -> Result<(Self, SelectiveRunReport), SelectiveDiscoveryError> {
        Self::resume_with_limits(contract, data, state, ctx, SelectiveLimits::DEFAULT)
    }

    /// [`Self::resume`] under the caller's bounds instead of [`SelectiveLimits::DEFAULT`]; the
    /// resumed adapter keeps them.
    ///
    /// # Errors
    ///
    /// As [`Self::resume`], with `limits.max_portable_receipts` as the receipt bound.
    #[doc(hidden)]
    pub fn resume_with_limits(
        contract: &StaticDiscoveryContract,
        data: Option<&TabularData>,
        state: &PortableDiscoveryState,
        ctx: &ExecutionContext,
        limits: SelectiveLimits,
    ) -> Result<(Self, SelectiveRunReport), SelectiveDiscoveryError> {
        let data = data.ok_or_else(missing_raw_data)?;
        let prepared = prepare_static(contract, data, ctx)?;
        let (live, report) = resume_candidate(prepared, state, &limits, |ci| {
            execute_static(contract, data, ci, ctx)
        })?;
        Ok((Self { live: Some(live), limits }, report))
    }
}

fn missing_raw_data() -> SelectiveDiscoveryError {
    statistics_invalid(
        antecedent_core::reason_details::selective_discovery::RAW_DATA_MISSING,
        "resume needs the raw data the statistics were computed from; receipts and graph \
         identities remain inspectable without it, but they cannot be validated or extended",
    )
}

/// The temporal selective-discovery adapter (PCMCI and PCMCI+ over a time series).
#[derive(Default)]
pub struct TemporalSelectiveDiscovery {
    live: Option<LiveState>,
    limits: SelectiveLimits,
}

impl std::fmt::Debug for TemporalSelectiveDiscovery {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TemporalSelectiveDiscovery")
            .field("has_state", &self.live.is_some())
            .finish_non_exhaustive()
    }
}

impl TemporalSelectiveDiscovery {
    /// An adapter with no retained state.
    #[must_use]
    pub const fn new() -> Self {
        Self { live: None, limits: SelectiveLimits::DEFAULT }
    }

    /// An adapter with no retained state whose store capacity and portable-state receipt
    /// bound are `limits` instead of [`SelectiveLimits::DEFAULT`].
    #[must_use]
    pub const fn with_limits(limits: SelectiveLimits) -> Self {
        Self { live: None, limits }
    }

    /// The bounds this adapter retains and exports under.
    #[must_use]
    pub const fn limits(&self) -> &SelectiveLimits {
        &self.limits
    }

    /// What `run` would reuse for this request, without executing anything.
    ///
    /// # Errors
    ///
    /// A contract or data the run would refuse.
    pub fn plan(
        &self,
        contract: &TemporalDiscoveryContract,
        data: &TimeSeriesData,
        ctx: &ExecutionContext,
    ) -> Result<DiscoveryPlan, SelectiveDiscoveryError> {
        let prepared = prepare_temporal(contract, data, ctx)?;
        Ok(DiscoveryPlan::between(self.live.as_ref().map(|l| &l.inputs), &prepared.inputs))
    }

    /// Discover on `data` under `contract`, reusing statistics where the plan allows.
    ///
    /// A refusal, an algorithm failure or a cancellation leaves the previously retained
    /// state, outcome and identities exactly as they were.
    ///
    /// # Errors
    ///
    /// A refused contract, a context whose seed is not the contract's, or an algorithm
    /// failure (data, test, graph, resource or cancellation).
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled DiscoverTemporal route, which runs this kernel function with the same inputs"
    )]
    pub fn run(
        &mut self,
        contract: &TemporalDiscoveryContract,
        data: &TimeSeriesData,
        ctx: &ExecutionContext,
    ) -> Result<SelectiveRunReport, SelectiveDiscoveryError> {
        self.run_kernel(contract, data, ctx)
    }

    #[doc(hidden)]
    pub fn run_kernel(
        &mut self,
        contract: &TemporalDiscoveryContract,
        data: &TimeSeriesData,
        ctx: &ExecutionContext,
    ) -> Result<SelectiveRunReport, SelectiveDiscoveryError> {
        let prepared = prepare_temporal(contract, data, ctx)?;
        let (state, report) =
            execute_candidate(self.live.as_ref(), prepared, &self.limits, |ci| {
                execute_temporal(contract, data, ci, ctx)
            })?;
        if let Some(state) = state {
            self.live = Some(state);
        }
        Ok(report)
    }

    /// The retained outcome.
    #[must_use]
    pub fn outcome(&self) -> Option<&DiscoveryOutcome> {
        self.live.as_ref().map(|l| &l.outcome)
    }

    /// The retained stage inputs.
    #[must_use]
    pub fn inputs(&self) -> Option<&StageInputs> {
        self.live.as_ref().map(|l| &l.inputs)
    }

    /// The retained data identity.
    #[must_use]
    pub fn data_identity(&self) -> Option<&DataIdentity> {
        self.live.as_ref().map(|l| &l.data)
    }

    /// Statistics currently retained.
    #[must_use]
    pub fn retained_statistics(&self) -> usize {
        self.live.as_ref().map_or(0, |l| l.store.len())
    }

    /// Export the retained run as a portable state. The state carries no raw data.
    ///
    /// # Errors
    ///
    /// Nothing retained, or more statistics than a portable state carries.
    pub fn export_state(&self) -> Result<PortableDiscoveryState, SelectiveDiscoveryError> {
        let live = self.live.as_ref().ok_or_else(|| {
            invalid(
                antecedent_core::reason_details::selective_discovery::NOTHING_RETAINED,
                "run discovery before exporting its state",
            )
        })?;
        export(live, &self.limits)
    }

    /// Resume from a portable state: replay retained statistics, recomputing missing queries only
    /// to verify that they are untestable.
    ///
    /// # Errors
    ///
    /// As [`StaticSelectiveDiscovery::resume`].
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled DiscoverTemporal route, which runs this kernel function with the same inputs"
    )]
    pub fn resume(
        contract: &TemporalDiscoveryContract,
        data: Option<&TimeSeriesData>,
        state: &PortableDiscoveryState,
        ctx: &ExecutionContext,
    ) -> Result<(Self, SelectiveRunReport), SelectiveDiscoveryError> {
        Self::resume_kernel(contract, data, state, ctx)
    }

    #[doc(hidden)]
    pub fn resume_kernel(
        contract: &TemporalDiscoveryContract,
        data: Option<&TimeSeriesData>,
        state: &PortableDiscoveryState,
        ctx: &ExecutionContext,
    ) -> Result<(Self, SelectiveRunReport), SelectiveDiscoveryError> {
        Self::resume_with_limits(contract, data, state, ctx, SelectiveLimits::DEFAULT)
    }

    /// [`Self::resume`] under the caller's bounds instead of [`SelectiveLimits::DEFAULT`]; the
    /// resumed adapter keeps them.
    ///
    /// # Errors
    ///
    /// As [`Self::resume`], with `limits.max_portable_receipts` as the receipt bound.
    #[doc(hidden)]
    pub fn resume_with_limits(
        contract: &TemporalDiscoveryContract,
        data: Option<&TimeSeriesData>,
        state: &PortableDiscoveryState,
        ctx: &ExecutionContext,
        limits: SelectiveLimits,
    ) -> Result<(Self, SelectiveRunReport), SelectiveDiscoveryError> {
        let data = data.ok_or_else(missing_raw_data)?;
        let prepared = prepare_temporal(contract, data, ctx)?;
        let (live, report) = resume_candidate(prepared, state, &limits, |ci| {
            execute_temporal(contract, data, ci, ctx)
        })?;
        Ok((Self { live: Some(live), limits }, report))
    }
}

/// Discover on `data` under a scope: the pairs the scope fixes are never tested, and every pair
/// with an affected endpoint is searched as the full search would search it.
///
/// The run starts from no retained state and retains nothing: the stage inputs of a retained
/// state do not carry the scope, so reuse across scopes would be unsound. The saving is the
/// work observed in the returned report (`ci_tests_attempted`) and nothing else.
///
/// # Errors
///
/// A scope the contract does not fit, a refused contract, a context whose seed is not the
/// contract's, or an algorithm failure.
#[deprecated(
    since = "3.1.0",
    note = "use the compiled DiscoverStatic route, which runs this kernel function with the same inputs"
)]
pub fn run_scoped_static(
    scoped: &ScopedDiscoveryContract,
    data: &TabularData,
    ctx: &ExecutionContext,
) -> Result<(DiscoveryOutcome, SelectiveRunReport), SelectiveDiscoveryError> {
    run_scoped_static_kernel(scoped, data, ctx)
}

#[doc(hidden)]
pub fn run_scoped_static_kernel(
    scoped: &ScopedDiscoveryContract,
    data: &TabularData,
    ctx: &ExecutionContext,
) -> Result<(DiscoveryOutcome, SelectiveRunReport), SelectiveDiscoveryError> {
    let (lowered, fixed) = scoped.scope.lower(&scoped.contract)?;
    let prepared = prepare_static(&lowered, data, ctx)?;
    let (state, report) = execute_candidate(None, prepared, &SelectiveLimits::DEFAULT, |ci| {
        execute_static_with(&lowered, &fixed, data, ci, ctx)
    })?;
    let state = state.ok_or_else(|| {
        invalid(
            antecedent_core::reason_details::selective_discovery::NOTHING_RETAINED,
            "a scoped run produced no outcome",
        )
    })?;
    Ok((state.outcome, report))
}

/// The contract and fixed separations a scope lowers to, for a refusal at specification time.
///
/// # Errors
///
/// A scope the contract does not fit.
pub fn lower_scope(
    scope: &super::scope::ScopeReceipt,
    contract: &StaticDiscoveryContract,
) -> Result<(), SelectiveDiscoveryError> {
    scope.lower(contract).map(|_| ())
}
