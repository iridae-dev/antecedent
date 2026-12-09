//! Selective discovery through the compiled structure-discovery route.
//!
//! A selective search is a structure search under a frozen contract of the selective adapter
//! (`antecedent_discovery::selective`): PC or FCI over a table, PCMCI or PCMCI+ over one series.
//! The adapter answers a test from a retained statistic only at an identical input coordinate,
//! so a fresh selective run and a resumed one return the same structure; resuming from a
//! [`PortableDiscoveryState`] reuses the statistics of the run that produced it.
//!
//! The search compiles as the `DiscoverStatic` or `DiscoverTemporal` route of its algorithm.
//! Its configuration digest binds the contract identity and, when it resumes, the identities of
//! the retained state (route, contract, data, receipts and result), so a resumed search is a
//! different program from a fresh one. A specification without a selective contract writes
//! nothing here and keeps the digest it always had.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::{Arc, Mutex, PoisonError};

use antecedent_contract::evidence_ledger::{Overlap, SourceId};
use antecedent_core::{
    CanonicalWriter, DiscoverQuery, DiscoveryMethod, ExecutionContext, SemanticDigest,
};
use antecedent_discovery::DiscoveryConstraints;
use antecedent_discovery::selective::{
    DiscoveryOutcome, PortableDiscoveryState, ScopeJustification, ScopeReceipt,
    ScopedDiscoveryContract, SelectiveDiscoveryError, SelectiveRunReport, StaticAlgorithm,
    StaticDiscoveryContract, StaticSelectiveDiscovery, TemporalAlgorithm,
    TemporalDiscoveryContract, TemporalSelectiveDiscovery, run_scoped_static_kernel,
};

use super::{DiscoverData, DiscoveredStructure, DiscoverySpec, SearchParams};
use crate::analysis::evidence_ledger::EvidenceLedgerSession;
use crate::error::CausalError;

/// The frozen contract of one selective search.
#[derive(Clone, Debug)]
pub(crate) enum SelectiveContract {
    /// PC or FCI over a table.
    Static(StaticDiscoveryContract),
    /// PCMCI or PCMCI+ over one series.
    Temporal(TemporalDiscoveryContract),
}

/// The adapter a retained selective session holds.
#[derive(Debug)]
pub(super) enum SessionAdapter {
    /// The static adapter.
    Static(StaticSelectiveDiscovery),
    /// The temporal adapter.
    Temporal(TemporalSelectiveDiscovery),
}

/// The adapter a session lends to one run of the compiled route.
pub(super) type SessionSlot = Arc<Mutex<SessionAdapter>>;

/// A selective search: its contract, the contract's identity and the state it resumes from.
#[derive(Clone, Debug)]
pub(crate) struct SelectiveSearch {
    contract: SelectiveContract,
    identity: [u8; 32],
    resume: Option<PortableDiscoveryState>,
    /// The scope a static search is localized to; `None` for a full search.
    scope: Option<ScopeReceipt>,
    /// The retained adapter this search runs on instead of a fresh one; never part of the
    /// search's identity.
    session: Option<SessionSlot>,
}

impl SelectiveSearch {
    pub(super) fn constraints(&self) -> &DiscoveryConstraints {
        match &self.contract {
            SelectiveContract::Static(contract) => &contract.constraints,
            SelectiveContract::Temporal(contract) => &contract.constraints,
        }
    }

    pub(super) fn max_lag(&self) -> u32 {
        match &self.contract {
            SelectiveContract::Static(_) => 0,
            SelectiveContract::Temporal(contract) => contract.constraints.temporal.max_lag.raw(),
        }
    }

    fn variables(&self) -> &[antecedent_core::VariableId] {
        match &self.contract {
            SelectiveContract::Static(contract) => &contract.variables,
            SelectiveContract::Temporal(contract) => &contract.variables,
        }
    }

    /// The configuration this search adds to the specification's digest.
    pub(super) fn write(&self, writer: &mut CanonicalWriter) {
        writer.text("selective").bytes(&self.identity);
        // A full search writes nothing more here and keeps the digest it always had.
        if let Some(scope) = &self.scope {
            writer.text("scope").bytes(&scope.identity());
        }
        match &self.resume {
            None => {
                writer.word(0);
            }
            Some(state) => {
                writer
                    .word(1)
                    .text(&state.route)
                    .bytes(&state.contract_identity)
                    .bytes(&state.data_identity)
                    .bytes(&state.receipts_identity)
                    .bytes(&state.result_identity);
            }
        }
    }
}

/// What a compiled selective search returned.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct SelectiveSearchResult {
    /// The outcome the adapter retained.
    pub outcome: DiscoveryOutcome,
    /// What the request reused and computed.
    pub report: SelectiveRunReport,
    /// The portable state a later search resumes from; `None` when the retained statistics
    /// exceed the adapter's portable limit, which is the adapter's export refusal.
    pub state: Option<PortableDiscoveryState>,
}

/// A selective refusal or failure as a compile error: an algorithm failure keeps its own
/// error, a refusal keeps its registered code and namespaced detail.
fn selective_error(error: SelectiveDiscoveryError) -> CausalError {
    match error {
        SelectiveDiscoveryError::Discovery(error) => CausalError::from(error),
        other => {
            let code = other.code().unwrap_or("invalid_argument");
            let message = format!("{}{code}: {other}", crate::error::REASON_PREFIX);
            CausalError::selective_refused(CausalError::Compile { message }, other)
        }
    }
}

pub(super) fn session_error(error: SelectiveDiscoveryError) -> CausalError {
    selective_error(error)
}

impl DiscoverySpec {
    fn selective(
        method: DiscoveryMethod,
        contract: SelectiveContract,
        identity: [u8; 32],
        ci_identity: String,
    ) -> Self {
        Self::new(
            method,
            SearchParams::Selective(Arc::new(SelectiveSearch {
                contract,
                identity,
                resume: None,
                scope: None,
                session: None,
            })),
            ci_identity,
        )
    }

    /// A static selective search (PC or FCI over a table) under `contract`.
    ///
    /// The study's search variables must be the contract's, in its order, and the execution
    /// context's master seed must be the contract's seed.
    ///
    /// # Errors
    ///
    /// The contract's own refusals (an invalid contract or an unknown test).
    pub fn selective_static(contract: StaticDiscoveryContract) -> Result<Self, CausalError> {
        let identity = contract.identity().map_err(selective_error)?;
        let (_, ci_identity) = contract.ci_test.resolve().map_err(selective_error)?;
        let method = match contract.algorithm {
            StaticAlgorithm::Pc => DiscoveryMethod::Pc,
            StaticAlgorithm::Fci => DiscoveryMethod::Fci,
        };
        Ok(Self::selective(method, SelectiveContract::Static(contract), identity, ci_identity))
    }

    /// A static selective search localized to a scope: the pairs the scope fixes are never
    /// tested, and every pair with an affected endpoint is searched as the full search would.
    ///
    /// The result is the structure of the full search restricted to the scope when the fixed
    /// statements are true and the tests are correct; a false fixed statement is not honoured
    /// silently, it shows as a structure that differs from the full search's. The run starts
    /// from no retained state and returns none, so it cannot resume.
    ///
    /// # Errors
    ///
    /// The contract's own refusals, or a scope the contract does not fit.
    pub fn scoped_static(scoped: ScopedDiscoveryContract) -> Result<Self, CausalError> {
        // Lower once here so a scope the contract does not fit is refused at specification time.
        let ScopedDiscoveryContract { contract, scope } = scoped;
        antecedent_discovery::selective::lower_scope(&scope, &contract).map_err(selective_error)?;
        let mut spec = Self::selective_static(contract)?;
        let SearchParams::Selective(selective) = &spec.search else {
            unreachable!("selective_static builds a selective search")
        };
        let mut scoped = SelectiveSearch::clone(selective);
        scoped.scope = Some(scope);
        spec.search = SearchParams::Selective(Arc::new(scoped));
        Ok(spec)
    }

    /// A temporal selective search (PCMCI or PCMCI+ over one series) under `contract`.
    ///
    /// The study's search variables must be the contract's, in its order, and the execution
    /// context's master seed must be the contract's seed.
    ///
    /// # Errors
    ///
    /// The contract's own refusals (an invalid contract or an unknown test).
    pub fn selective_temporal(contract: TemporalDiscoveryContract) -> Result<Self, CausalError> {
        let identity = contract.identity().map_err(selective_error)?;
        let (_, ci_identity) = contract.ci_test.resolve().map_err(selective_error)?;
        let method = match contract.algorithm {
            TemporalAlgorithm::Pcmci => DiscoveryMethod::Pcmci,
            TemporalAlgorithm::PcmciPlus => DiscoveryMethod::PcmciPlus,
        };
        Ok(Self::selective(method, SelectiveContract::Temporal(contract), identity, ci_identity))
    }

    /// The same selective search resumed from `state`: the adapter verifies the state against
    /// the contract and the study's data and reuses its statistics.
    ///
    /// # Errors
    ///
    /// A specification that is not a selective search.
    pub fn resuming(mut self, state: PortableDiscoveryState) -> Result<Self, CausalError> {
        let SearchParams::Selective(selective) = &self.search else {
            return Err(crate::compile_reason!(
                "invalid_argument",
                "only a selective search resumes from a portable state; build it with \
                 DiscoverySpec::selective_static or DiscoverySpec::selective_temporal"
            ));
        };
        if selective.scope.is_some() {
            return Err(crate::compile_reason!(
                "invalid_argument",
                "a scoped search retains no state, so it cannot resume"
            ));
        }
        let mut resumed = SelectiveSearch::clone(selective);
        resumed.resume = Some(state);
        self.search = SearchParams::Selective(Arc::new(resumed));
        Ok(self)
    }

    /// The same selective search run on the retained adapter in `slot`.
    pub(super) fn on_session(mut self, slot: SessionSlot) -> Self {
        if let SearchParams::Selective(selective) = &self.search {
            let mut retained = SelectiveSearch::clone(selective);
            retained.session = Some(slot);
            self.search = SearchParams::Selective(Arc::new(retained));
        }
        self
    }
}

fn finish(
    outcome: Option<&DiscoveryOutcome>,
    state: Result<PortableDiscoveryState, SelectiveDiscoveryError>,
    report: SelectiveRunReport,
) -> Result<DiscoveredStructure, CausalError> {
    let outcome = outcome.cloned().ok_or_else(|| {
        crate::compile_reason!("invalid_argument", "the selective search retained no outcome")
    })?;
    Ok(DiscoveredStructure::Selective(Box::new(SelectiveSearchResult {
        outcome,
        report,
        state: state.ok(),
    })))
}

/// Run `selective` on the study's data through its adapter: a fresh run, or a resume from the
/// retained state.
pub(super) fn run_selective(
    selective: &SelectiveSearch,
    query: &DiscoverQuery,
    data: &DiscoverData<'_>,
    ctx: &ExecutionContext,
) -> Result<DiscoveredStructure, CausalError> {
    if *query.variables != *selective.variables() {
        return Err(crate::compile_reason!(
            "invalid_argument",
            "the study searches other variables than the selective contract declares; build the \
             study over the contract's variables in its order"
        ));
    }
    if let Some(slot) = &selective.session {
        return run_on_session(slot, selective, data, ctx);
    }
    if let (Some(scope), SelectiveContract::Static(contract), DiscoverData::Tabular(table)) =
        (&selective.scope, &selective.contract, data)
    {
        let scoped = ScopedDiscoveryContract { contract: contract.clone(), scope: scope.clone() };
        return scoped_static_search(&scoped, table, ctx)
            .map(|result| DiscoveredStructure::Selective(Box::new(result)));
    }
    match (&selective.contract, data) {
        (SelectiveContract::Static(contract), DiscoverData::Tabular(table)) => {
            let (adapter, report) = if let Some(state) = &selective.resume {
                StaticSelectiveDiscovery::resume_kernel(contract, Some(*table), state, ctx)
                    .map_err(selective_error)?
            } else {
                let mut adapter = StaticSelectiveDiscovery::new();
                let report = adapter.run_kernel(contract, table, ctx).map_err(selective_error)?;
                (adapter, report)
            };
            finish(adapter.outcome(), adapter.export_state(), report)
        }
        (SelectiveContract::Temporal(contract), DiscoverData::Series(series)) => {
            let (adapter, report) = if let Some(state) = &selective.resume {
                TemporalSelectiveDiscovery::resume_kernel(contract, Some(*series), state, ctx)
                    .map_err(selective_error)?
            } else {
                let mut adapter = TemporalSelectiveDiscovery::new();
                let report = adapter.run_kernel(contract, series, ctx).map_err(selective_error)?;
                (adapter, report)
            };
            finish(adapter.outcome(), adapter.export_state(), report)
        }
        _ => Err(crate::compile_reason!(
            "data_modality_not_supported",
            "a static selective search reads a table and a temporal selective search reads one \
             series"
        )),
    }
}

/// Run `selective` on the adapter a session retains: a run extends its statistics, a resume
/// replaces the adapter with the one the state rebuilds. The adapter keeps what it retains
/// when the run refuses or fails.
fn run_on_session(
    slot: &SessionSlot,
    selective: &SelectiveSearch,
    data: &DiscoverData<'_>,
    ctx: &ExecutionContext,
) -> Result<DiscoveredStructure, CausalError> {
    let mut guard = slot.lock().unwrap_or_else(PoisonError::into_inner);
    let (report, outcome) = match (&selective.contract, data, &mut *guard) {
        (
            SelectiveContract::Static(contract),
            DiscoverData::Tabular(table),
            SessionAdapter::Static(adapter),
        ) => {
            let report = if let Some(state) = &selective.resume {
                let (resumed, report) =
                    StaticSelectiveDiscovery::resume_kernel(contract, Some(*table), state, ctx)
                        .map_err(selective_error)?;
                *adapter = resumed;
                report
            } else {
                adapter.run_kernel(contract, table, ctx).map_err(selective_error)?
            };
            (report, adapter.outcome().cloned())
        }
        (
            SelectiveContract::Temporal(contract),
            DiscoverData::Series(series),
            SessionAdapter::Temporal(adapter),
        ) => {
            let report = if let Some(state) = &selective.resume {
                let (resumed, report) =
                    TemporalSelectiveDiscovery::resume_kernel(contract, Some(*series), state, ctx)
                        .map_err(selective_error)?;
                *adapter = resumed;
                report
            } else {
                adapter.run_kernel(contract, series, ctx).map_err(selective_error)?
            };
            (report, adapter.outcome().cloned())
        }
        _ => {
            return Err(crate::compile_reason!(
                "data_modality_not_supported",
                "a static selective search reads a table and a temporal selective search reads \
                 one series"
            ));
        }
    };
    let outcome = outcome.ok_or_else(|| {
        crate::compile_reason!("invalid_argument", "the selective search retained no outcome")
    })?;
    // The session exports its retained state on request, so a run does not copy it here.
    Ok(DiscoveredStructure::Selective(Box::new(SelectiveSearchResult {
        outcome,
        report,
        state: None,
    })))
}

/// Refuse a scope whose fixed statements were derived from the rows the search reads.
///
/// `data_sources` are the ledger sources of the observations the search reads. Every ledger
/// source that justifies a fixed statement must be independent of each of them; a shared
/// observation is `knowledge_from_same_data`, and an overlap the ledger cannot decide is
/// `knowledge_overlap_undecidable`, never independence. A declared assumption is not evidence
/// and is not checked here: it stays an assertion the receipt reports.
///
/// # Errors
///
/// The refusal above; a source the ledger does not hold is undecidable.
pub fn check_scope_independence(
    scope: &ScopeReceipt,
    data_sources: &[SourceId],
    ledger: &EvidenceLedgerSession,
) -> Result<(), SelectiveDiscoveryError> {
    use antecedent_core::reason_details::selective_discovery as detail;
    for justification in scope.fixed().iter().map(|s| &s.justification) {
        let ScopeJustification::LedgerSource(digest) = justification else { continue };
        let source = SourceId::from_digest(SemanticDigest::from_bytes(*digest));
        for data in data_sources {
            let overlap = if *data == source {
                Overlap::SharedObservations { shared: 1 }
            } else {
                ledger.ledger().overlap(source, *data).map_err(|error| {
                    SelectiveDiscoveryError::refused(
                        antecedent_core::reason_code!("evidence_overlap_unknown"),
                        detail::KNOWLEDGE_OVERLAP_UNDECIDABLE,
                        format!("the ledger could not decide the overlap: {error}"),
                    )
                })?
            };
            let refusal = match overlap {
                Overlap::Independent => continue,
                Overlap::SharedObservations { .. } => SelectiveDiscoveryError::refused(
                    antecedent_core::reason_code!("evidence_double_counted"),
                    detail::KNOWLEDGE_FROM_SAME_DATA,
                    "derive the fixed statements from observations the search does not read",
                ),
                _ => SelectiveDiscoveryError::refused(
                    antecedent_core::reason_code!("evidence_overlap_unknown"),
                    detail::KNOWLEDGE_OVERLAP_UNDECIDABLE,
                    "record the observation identities of both sources in the ledger",
                ),
            };
            return Err(refusal);
        }
    }
    Ok(())
}

/// The question of the scoped static search: the entry declares no input of its own.
fn scoped_search_question(entry: &str) -> [u8; 32] {
    crate::analysis::supplied_identity::Declaration::new(entry).finish()
}

/// Discover on `table` under a scope, as the compiled unit `ScopedStaticSearch`.
///
/// The pairs the scope fixes are never tested; every pair with an affected endpoint is searched
/// as the full search would search it. The run starts from no retained state and returns none.
///
/// # Errors
///
/// A scope the contract does not fit, an algorithm failure, or a release build's refusal of a
/// unit without a current verification pass.
pub fn scoped_static_search(
    scoped: &ScopedDiscoveryContract,
    table: &antecedent_data::TabularData,
    ctx: &ExecutionContext,
) -> Result<SelectiveSearchResult, CausalError> {
    const ENTRY: &str = "antecedent.selective_discovery.scoped_static_search";
    let question = scoped_search_question(ENTRY);
    let (ctx, publication) = crate::analysis::supplied_terminal::enter_family(
        ctx,
        crate::planner::lowered::ProgramCell::ScopedStaticSearch,
        ENTRY,
        question,
    )
    .map_err(|refusal| crate::compile_reason!("route_not_supported", "{refusal}"))?;
    publication.finish_without_product(
        run_scoped_static_kernel(scoped, table, &ctx)
            .map(|(outcome, report)| SelectiveSearchResult { outcome, report, state: None })
            .map_err(selective_error),
    )
}

#[cfg(test)]
mod question_tests {
    use super::scoped_search_question;

    #[test]
    fn the_scoped_search_question_is_stable_and_named_by_its_entry() {
        let entry = "antecedent.selective_discovery.scoped_static_search";
        assert_eq!(scoped_search_question(entry), scoped_search_question(entry));
        assert_ne!(scoped_search_question(entry), scoped_search_question("another.entry"));
    }
}
