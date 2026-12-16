//! A selective search that keeps its adapter between calls.
//!
//! A [`SelectiveDiscoverySession`] holds the live selective adapter (PC or FCI over a table,
//! PCMCI or PCMCI+ over one series) and runs every search through the compiled
//! `DiscoverStatic` or `DiscoverTemporal` route: each run builds the study of the contract's
//! selective specification over the supplied data and lends the session's adapter to that
//! program, so the adapter reuses the statistics it retains exactly as a direct run on it
//! does. A refusal, a failure or a cancellation leaves the retained state, outcome and
//! identities as they were. [`SelectiveDiscoverySession::plan`] reports what a run would reuse
//! without executing.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::{Arc, Mutex, PoisonError};

use antecedent_core::ExecutionContext;
use antecedent_data::{TabularData, TimeSeriesData};
use antecedent_discovery::selective::{
    DataIdentity, DiscoveryOutcome, DiscoveryPlan, PortableDiscoveryState, SelectiveRunReport,
    StageInputs, StaticDiscoveryContract, StaticSelectiveDiscovery, TemporalDiscoveryContract,
    TemporalSelectiveDiscovery,
};

use super::selective_route::{SessionAdapter, SessionSlot, session_error};
use super::{CompiledExecution, DiscoveredStructure, DiscoverySpec};
use crate::error::CausalError;

/// One selective-discovery adapter, static or temporal, and the state it retains.
#[derive(Debug)]
pub struct SelectiveDiscoverySession {
    adapter: SessionAdapter,
}

/// A selective study prepared without consuming a session's current statistics.
/// It borrows the current adapter only during execution. A different contract
/// can run on that session between two uses of this study.
pub struct PreparedSelectiveSearch {
    study: Arc<crate::PreparedStudy>,
    slot: SessionSlot,
}

impl PreparedSelectiveSearch {
    /// Run under the current session's reuse rules, without accepting the graph.
    ///
    /// # Errors
    /// Refuses a different adapter kind or any failure of the compiled search.
    pub fn run(
        &mut self,
        session: &mut SelectiveDiscoverySession,
        ctx: &ExecutionContext,
    ) -> Result<SelectiveRunReport, CausalError> {
        let mut slot = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
        if std::mem::discriminant(&*slot) != std::mem::discriminant(&session.adapter) {
            return Err(wrong_adapter());
        }
        // Never hold the slot lock while the discovery engine borrows it.
        std::mem::swap(&mut *slot, &mut session.adapter);
        drop(slot);
        let loan = AdapterLoan { session, slot: &self.slot };
        let result = CompiledExecution::run_prepared(Arc::clone(&self.study), ctx);
        drop(loan);
        selective_report(&result?)
    }
}

struct AdapterLoan<'a> {
    session: &'a mut SelectiveDiscoverySession,
    slot: &'a SessionSlot,
}

impl Drop for AdapterLoan<'_> {
    fn drop(&mut self) {
        let mut slot = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
        std::mem::swap(&mut *slot, &mut self.session.adapter);
    }
}

fn fresh_like(adapter: &SessionAdapter) -> SessionAdapter {
    match adapter {
        SessionAdapter::Static(_) => SessionAdapter::Static(StaticSelectiveDiscovery::new()),
        SessionAdapter::Temporal(_) => SessionAdapter::Temporal(TemporalSelectiveDiscovery::new()),
    }
}

/// The report of the selective search a compiled execution ran.
fn selective_report(execution: &CompiledExecution) -> Result<SelectiveRunReport, CausalError> {
    match execution.result().discovery().map(|payload| &payload.structure) {
        Some(DiscoveredStructure::Selective(found)) => Ok(found.report.clone()),
        _ => Err(crate::compile_reason!(
            "invalid_argument",
            "the compiled search returned no selective outcome"
        )),
    }
}

impl SelectiveDiscoverySession {
    /// A session over the static adapter with no retained state.
    #[must_use]
    pub fn static_search() -> Self {
        Self { adapter: SessionAdapter::Static(StaticSelectiveDiscovery::new()) }
    }

    /// A session over the temporal adapter with no retained state.
    #[must_use]
    pub fn temporal_search() -> Self {
        Self { adapter: SessionAdapter::Temporal(TemporalSelectiveDiscovery::new()) }
    }

    /// Lend the adapter to one compiled run and take it back afterwards, whatever the run
    /// returned. A run that panics leaves the session with no retained state.
    fn lend<T>(
        &mut self,
        run: impl FnOnce(SessionSlot) -> Result<T, CausalError>,
    ) -> Result<T, CausalError> {
        let fresh = fresh_like(&self.adapter);
        let slot = Arc::new(Mutex::new(std::mem::replace(&mut self.adapter, fresh)));
        let result = run(Arc::clone(&slot));
        let mut guard = slot.lock().unwrap_or_else(PoisonError::into_inner);
        let placeholder = fresh_like(&guard);
        self.adapter = std::mem::replace(&mut *guard, placeholder);
        result
    }

    fn run_table(
        &mut self,
        spec: Result<DiscoverySpec, CausalError>,
        variables: Arc<[antecedent_core::VariableId]>,
        data: TabularData,
        ctx: &ExecutionContext,
    ) -> Result<SelectiveRunReport, CausalError> {
        let spec = spec?;
        self.lend(|slot| {
            let study =
                crate::Study::tabular(data).discovery(spec.on_session(slot), variables).build()?;
            selective_report(&CompiledExecution::run(&study, ctx)?)
        })
    }

    fn run_series(
        &mut self,
        spec: Result<DiscoverySpec, CausalError>,
        variables: Arc<[antecedent_core::VariableId]>,
        data: TimeSeriesData,
        ctx: &ExecutionContext,
    ) -> Result<SelectiveRunReport, CausalError> {
        let spec = spec?;
        self.lend(|slot| {
            let study =
                crate::Study::series(data).discovery(spec.on_session(slot), variables).build()?;
            selective_report(&CompiledExecution::run(&study, ctx)?)
        })
    }

    /// Bind a temporal search to an immutable data snapshot without running it.
    ///
    /// # Errors
    /// Refuses an incompatible adapter or an invalid study declaration.
    pub fn prepare_temporal(
        &self,
        contract: &TemporalDiscoveryContract,
        data: TimeSeriesData,
        ctx: &ExecutionContext,
    ) -> Result<PreparedSelectiveSearch, CausalError> {
        if !matches!(&self.adapter, SessionAdapter::Temporal(_)) {
            return Err(wrong_adapter());
        }
        let slot = Arc::new(Mutex::new(fresh_like(&self.adapter)));
        let spec =
            DiscoverySpec::selective_temporal(contract.clone())?.on_session(Arc::clone(&slot));
        let variables: Arc<[antecedent_core::VariableId]> =
            Arc::from(contract.variables.as_slice());
        let study = crate::Study::series(data).discovery(spec, variables).build()?;
        let prepared =
            study.prepare(ctx).map_err(|error| CompiledExecution::stage_error(error, true))?;
        Ok(PreparedSelectiveSearch { study: Arc::new(prepared), slot })
    }

    /// Bind a static search to an immutable data snapshot without running it.
    ///
    /// # Errors
    /// Refuses an incompatible adapter or an invalid study declaration.
    pub fn prepare_static(
        &self,
        contract: &StaticDiscoveryContract,
        data: TabularData,
        ctx: &ExecutionContext,
    ) -> Result<PreparedSelectiveSearch, CausalError> {
        if !matches!(&self.adapter, SessionAdapter::Static(_)) {
            return Err(wrong_adapter());
        }
        let slot = Arc::new(Mutex::new(fresh_like(&self.adapter)));
        let spec = DiscoverySpec::selective_static(contract.clone())?.on_session(Arc::clone(&slot));
        let variables: Arc<[antecedent_core::VariableId]> =
            Arc::from(contract.variables.as_slice());
        let study = crate::Study::tabular(data).discovery(spec, variables).build()?;
        let prepared =
            study.prepare(ctx).map_err(|error| CompiledExecution::stage_error(error, true))?;
        Ok(PreparedSelectiveSearch { study: Arc::new(prepared), slot })
    }

    /// Discover on `data` under `contract` through the compiled `DiscoverStatic` route,
    /// reusing the statistics the session retains where the plan allows.
    ///
    /// The context's master seed must be the contract's. A refusal, a failure or a cancellation
    /// leaves the retained state exactly as it was; a selective refusal carries its typed
    /// record ([`CausalError::selective_refusal`]).
    ///
    /// # Errors
    ///
    /// The contract's refusals, a session that holds the temporal adapter, an algorithm
    /// failure or a cancellation.
    pub fn run_static(
        &mut self,
        contract: &StaticDiscoveryContract,
        data: TabularData,
        ctx: &ExecutionContext,
    ) -> Result<SelectiveRunReport, CausalError> {
        let variables: Arc<[antecedent_core::VariableId]> =
            Arc::from(contract.variables.as_slice());
        self.run_table(DiscoverySpec::selective_static(contract.clone()), variables, data, ctx)
    }

    /// Discover on `data` under `contract` through the compiled `DiscoverTemporal` route,
    /// reusing the statistics the session retains where the plan allows.
    ///
    /// # Errors
    ///
    /// As [`Self::run_static`], with a session that holds the static adapter refused.
    pub fn run_temporal(
        &mut self,
        contract: &TemporalDiscoveryContract,
        data: TimeSeriesData,
        ctx: &ExecutionContext,
    ) -> Result<SelectiveRunReport, CausalError> {
        let variables: Arc<[antecedent_core::VariableId]> =
            Arc::from(contract.variables.as_slice());
        self.run_series(DiscoverySpec::selective_temporal(contract.clone()), variables, data, ctx)
    }

    /// A session whose adapter is rebuilt from `state` through the compiled `DiscoverStatic`
    /// route, with the report of the replay.
    ///
    /// `data` is the raw data the statistics were computed from; `None` is refused.
    ///
    /// # Errors
    ///
    /// Missing raw data, data or configuration that differ from the state's, an invalid or
    /// incomplete receipt set, or a replay that does not reproduce the recorded result.
    pub fn resume_static(
        contract: &StaticDiscoveryContract,
        data: Option<TabularData>,
        state: &PortableDiscoveryState,
        ctx: &ExecutionContext,
    ) -> Result<(Self, SelectiveRunReport), CausalError> {
        let mut session = Self::static_search();
        let Some(data) = data else {
            StaticSelectiveDiscovery::resume_kernel(contract, None, state, ctx)
                .map_err(session_error)?;
            return Err(crate::compile_reason!("invalid_argument", "resume needs the raw data"));
        };
        let variables: Arc<[antecedent_core::VariableId]> =
            Arc::from(contract.variables.as_slice());
        let spec = DiscoverySpec::selective_static(contract.clone())
            .and_then(|spec| spec.resuming(state.clone()));
        let report = session.run_table(spec, variables, data, ctx)?;
        Ok((session, report))
    }

    /// A session whose adapter is rebuilt from `state` through the compiled `DiscoverTemporal`
    /// route, with the report of the replay.
    ///
    /// # Errors
    ///
    /// As [`Self::resume_static`].
    pub fn resume_temporal(
        contract: &TemporalDiscoveryContract,
        data: Option<TimeSeriesData>,
        state: &PortableDiscoveryState,
        ctx: &ExecutionContext,
    ) -> Result<(Self, SelectiveRunReport), CausalError> {
        let mut session = Self::temporal_search();
        let Some(data) = data else {
            TemporalSelectiveDiscovery::resume_kernel(contract, None, state, ctx)
                .map_err(session_error)?;
            return Err(crate::compile_reason!("invalid_argument", "resume needs the raw data"));
        };
        let variables: Arc<[antecedent_core::VariableId]> =
            Arc::from(contract.variables.as_slice());
        let spec = DiscoverySpec::selective_temporal(contract.clone())
            .and_then(|spec| spec.resuming(state.clone()));
        let report = session.run_series(spec, variables, data, ctx)?;
        Ok((session, report))
    }

    /// What a static run would reuse for this request, without executing anything.
    ///
    /// # Errors
    ///
    /// A contract or data the run would refuse, or a session that holds the temporal adapter.
    pub fn plan_static(
        &self,
        contract: &StaticDiscoveryContract,
        data: &TabularData,
        ctx: &ExecutionContext,
    ) -> Result<DiscoveryPlan, CausalError> {
        match &self.adapter {
            SessionAdapter::Static(adapter) => {
                adapter.plan(contract, data, ctx).map_err(session_error)
            }
            SessionAdapter::Temporal(_) => Err(wrong_adapter()),
        }
    }

    /// What a temporal run would reuse for this request, without executing anything.
    ///
    /// # Errors
    ///
    /// A contract or data the run would refuse, or a session that holds the static adapter.
    pub fn plan_temporal(
        &self,
        contract: &TemporalDiscoveryContract,
        data: &TimeSeriesData,
        ctx: &ExecutionContext,
    ) -> Result<DiscoveryPlan, CausalError> {
        match &self.adapter {
            SessionAdapter::Temporal(adapter) => {
                adapter.plan(contract, data, ctx).map_err(session_error)
            }
            SessionAdapter::Static(_) => Err(wrong_adapter()),
        }
    }

    /// The retained outcome, or `None` before any run.
    #[must_use]
    pub fn outcome(&self) -> Option<&DiscoveryOutcome> {
        match &self.adapter {
            SessionAdapter::Static(adapter) => adapter.outcome(),
            SessionAdapter::Temporal(adapter) => adapter.outcome(),
        }
    }

    /// The retained stage inputs.
    #[must_use]
    pub fn inputs(&self) -> Option<&StageInputs> {
        match &self.adapter {
            SessionAdapter::Static(adapter) => adapter.inputs(),
            SessionAdapter::Temporal(adapter) => adapter.inputs(),
        }
    }

    /// The retained data identity.
    #[must_use]
    pub fn data_identity(&self) -> Option<&DataIdentity> {
        match &self.adapter {
            SessionAdapter::Static(adapter) => adapter.data_identity(),
            SessionAdapter::Temporal(adapter) => adapter.data_identity(),
        }
    }

    /// Statistics currently retained.
    #[must_use]
    pub fn retained_statistics(&self) -> usize {
        match &self.adapter {
            SessionAdapter::Static(adapter) => adapter.retained_statistics(),
            SessionAdapter::Temporal(adapter) => adapter.retained_statistics(),
        }
    }

    /// The retained run as a portable state: configuration and stage identities, statistic
    /// receipts and the graph and result identities, with no raw data.
    ///
    /// # Errors
    ///
    /// Nothing retained, or more statistics than a portable state carries.
    pub fn export_state(&self) -> Result<PortableDiscoveryState, CausalError> {
        match &self.adapter {
            SessionAdapter::Static(adapter) => adapter.export_state(),
            SessionAdapter::Temporal(adapter) => adapter.export_state(),
        }
        .map_err(session_error)
    }
}

fn wrong_adapter() -> CausalError {
    crate::compile_reason!(
        "data_modality_not_supported",
        "a static selective search reads a table and a temporal selective search reads one series"
    )
}
