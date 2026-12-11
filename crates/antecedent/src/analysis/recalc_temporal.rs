//! Shared-plan point execution of checked binary whole-history functionals over any number of steps.
// SPDX-License-Identifier: MIT OR Apache-2.0

#[path = "recalc_temporal_studentized.rs"]
mod studentized;

use super::recalc_common::Fields;
use super::recalc_receipt::{
    Counter, DecisionValue, LawValue, RecalcOutcome, RecalcRequestCode, RecalcRunError,
    ReceiptRecorder, UtilitySpec, decide,
};
use antecedent_core::recalc::{
    Boundary, RecalcCapabilities, RecalcPlan, RequestSupport, ResumeContext, RetargetSupport,
    Stage, StageIdentities, StageIdentity, StageStatus,
};
use antecedent_core::{
    DependenceGroup, DistributionAvailability, EvidenceCatalog, EvidenceKind, EvidenceRegime,
    ExecutionContext, RegimeBinding, RegimeId, RegimeKind, SamplingDesign, Value, VariableDomain,
    VariableId, reason_code,
};
use antecedent_estimate::{
    EstimationError,
    temporal_dependent_interval::{
        DependentIntervalConfig, SequenceHistory, TemporalUnitPanel, UnitHistories,
    },
    temporal_history_fit::{FittedSequenceHistory, fit_binary_history_joint},
    temporal_initial_state::{InitialStateLaw, InitialStatePopulation},
};
use antecedent_expr::execution_counts::{StaticWorkCounts, count_static_work};
use antecedent_expr::{
    Assignment, ExactDiscreteLaw, ExactDistribution, ExactEvaluationLimits, ExactEvaluationPlan,
    ExactEvaluationSpec, ExactTransportData, LawTolerance,
};
use antecedent_graph::{Admg, DenseNodeId, SelectionDiagram};
use antecedent_identify::sid::{
    SidLimits,
    scenarios::ScenarioCoordinate,
    temporal_initial_shift::{
        CheckedInitialShiftSource, INITIAL_SHIFT_SOURCE_RULE, identify_initial_shift_source,
    },
    temporal_sequence::{TemporalSequenceSpec, TemporalSlots},
};
pub use antecedent_io::temporal_recalc_artifact::{
    TEMPORAL_RECALC_INFERENCE, TemporalFunctionalWire as TemporalFunctional, TemporalHistoryWire,
    TemporalRecalcArtifactWire, TemporalRecalcRequestWire as TemporalRequest, TemporalUnitWire,
};
use antecedent_io::{
    IoError,
    mz_transport_artifact::MzTransportPointWire,
    temporal_recalc_artifact::{TemporalInitialShiftReportWire, TemporalSourceIdProofWire},
};
use std::{collections::BTreeMap, sync::Arc};

/// The identification search budget of `ctx`: its recursion work limit bounds both the
/// subproblems visited and, since each level of recursion is one subproblem, the depth.
fn search_limits(ctx: &ExecutionContext) -> SidLimits {
    let steps = usize::try_from(ctx.id_work_limit()).unwrap_or(usize::MAX);
    SidLimits { steps, depth: steps }
}
/// The exact-evaluation budget of `ctx`: expression operations and provider row inspections are
/// charged to its composition work limit. The nesting depth is the evaluator's own recursion
/// bound, which protects the stack and does not depend on the request's size.
fn evaluation_limits(ctx: &ExecutionContext) -> ExactEvaluationLimits {
    ExactEvaluationLimits {
        operations: usize::try_from(ctx.composition_work_limit()).unwrap_or(usize::MAX),
        ..ExactEvaluationLimits::default()
    }
}
/// Binary coordinates a history of `horizon` steps has: the state, each step's action and each
/// later step's covariate, and the outcome. Saturates rather than wrapping.
const fn coordinate_count(horizon: usize) -> usize {
    horizon.saturating_mul(2).saturating_add(1)
}
/// Names of the coordinates in time order: `s0, a1, l2, a2, ..., y`.
fn coordinate_names(horizon: usize) -> Vec<String> {
    let mut names = vec!["s0".to_owned(), "a1".to_owned()];
    for step in 2..=horizon {
        names.extend([format!("l{step}"), format!("a{step}")]);
    }
    names.push("y".to_owned());
    names
}
/// The coordinate of the action of 0-based `step`.
fn action_variable(step: usize) -> VariableId {
    v(u32::try_from(2 * step + 1).unwrap_or(u32::MAX))
}
/// The coordinate of the outcome of a history of `horizon` steps.
fn outcome_variable(horizon: usize) -> VariableId {
    v(u32::try_from(2 * horizon).unwrap_or(u32::MAX))
}
/// Slice of each coordinate in variable order: the state in slice 0, the first action in slice
/// 1, each later step's covariate and action in that step's slice and the outcome in the last.
fn lag_alignment(horizon: usize) -> Vec<u8> {
    let slice = |step: usize| u8::try_from(step).unwrap_or(u8::MAX);
    let mut alignment = vec![0, 1];
    for step in 2..=horizon {
        alignment.extend([slice(step), slice(step)]);
    }
    alignment.push(slice(horizon));
    alignment
}
/// Joint cells the retained source joint has under the default composition work limit (see
/// [`data`]); a context with a larger limit admits proportionally more.
const BASELINE_JOINT_CELLS: usize = 4096;
/// Bytes one retained joint cell holds (`f64` probability).
const JOINT_CELL_BYTES: u64 = 8;
fn id(label: &str, text: &str) -> StageIdentity {
    StageIdentity::of(label, &[text.as_bytes()])
}
fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}
/// Typed planner, checked proof, support or source-artifact refusal.
#[derive(Debug)]
pub enum TemporalRunError {
    /// Shared stage planner, cancellation or malformed request.
    Recalc(RecalcRunError),
    /// Existing checked temporal identification/artifact failure.
    Io(IoError),
    /// Existing whole-history mechanism/support failure.
    Estimation(EstimationError),
}
impl From<RecalcRunError> for TemporalRunError {
    fn from(e: RecalcRunError) -> Self {
        Self::Recalc(e)
    }
}
impl From<IoError> for TemporalRunError {
    fn from(e: IoError) -> Self {
        Self::Io(e)
    }
}
impl From<EstimationError> for TemporalRunError {
    fn from(e: EstimationError) -> Self {
        Self::Estimation(e)
    }
}
impl std::fmt::Display for TemporalRunError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Recalc(e) => write!(f, "{e}"),
            Self::Io(e) => write!(f, "{e}"),
            Self::Estimation(e) => write!(f, "{e}"),
        }
    }
}
impl std::error::Error for TemporalRunError {}
fn refusal(detail: &str) -> TemporalRunError {
    IoError::Refused { code: reason_code!("route_not_supported"), message: detail.into() }.into()
}
/// A refusal of work the execution context's limits do not fund.
fn resource_limit(message: &str) -> TemporalRunError {
    IoError::Refused {
        code: reason_code!("execution_resource_limit"),
        message: format!(
            "{}: {message}",
            antecedent_core::reason_details::recalc::WORK_LIMIT_EXCEEDED
        ),
    }
    .into()
}
/// Admit the request against `ctx` before any of it is copied or fitted, returning the lease that
/// holds the panel and the retained joint for the run.
///
/// The retained source joint is dense: `2^(2 x horizon + 1)` cells of eight bytes. The cells are
/// admitted against the composition work limit (`BASELINE_JOINT_CELLS` under its default,
/// scaled in proportion to the limit) and the memory limit; the horizon has no other bound. The
/// panel is `PANEL_BYTES_PER_HISTORY` bytes per history and `PANEL_BYTES_PER_UNIT` per unit, plus
/// the snapshot and initial-state identifiers, against the memory limit.
fn validate(
    r: &TemporalRequest,
    ctx: &ExecutionContext,
) -> Result<antecedent_core::execution::AdmissionLease, TemporalRunError> {
    UtilitySpec { benefit_per_unit: r.benefit_per_unit, cost: r.cost }.validate()?;
    if ctx.cancellation.is_cancelled() {
        return Err(RecalcRunError::Request(RecalcRequestCode::Cancelled).into());
    }
    // The retained source joint has two levels per coordinate.
    let joint_cells = u32::try_from(coordinate_count(r.horizon))
        .ok()
        .and_then(|coordinates| 1_usize.checked_shl(coordinates));
    let breach = joint_cells.map(|cells| {
        antecedent_io::context_replay_breach(ctx, BASELINE_JOINT_CELLS, JOINT_CELL_BYTES, cells)
    });
    if r.horizon != 0 && breach == Some(Some(antecedent_io::ReplayBreach::Memory)) {
        return Err(RecalcRunError::Request(RecalcRequestCode::MemoryBudgetExceeded).into());
    }
    if r.horizon == 0 {
        return Err(refusal("temporal_transport.horizon: a recalculation needs at least one step"));
    }
    if breach.is_none_or(|breach| breach.is_some()) {
        return Err(resource_limit(&format!(
            "the retained joint over a history of {} steps has 2^{} cells, above what the \
             composition work limit {} funds; next attempt: shorten the history or raise the \
             composition work limit",
            r.horizon,
            coordinate_count(r.horizon),
            ctx.composition_work_limit()
        )));
    }
    if r.lag_alignment != lag_alignment(r.horizon) {
        return Err(refusal(
            antecedent_core::reason_details::temporal_refresh::LAG_ALIGNMENT_CHANGED,
        ));
    }
    if r.units.iter().flat_map(|u| &u.histories).any(|h| !h.is_well_formed(r.horizon))
        || r.functional.sequences().iter().any(|sequence| sequence.len() != r.horizon)
    {
        return Err(refusal(
            "temporal_transport.invalid_sequence: every history and sequence needs one action per \
             step",
        ));
    }
    if r.selection_targets != [0] || !r.bidirected.is_empty() {
        return Err(refusal(
            "temporal_initial_shift.source_scope: requires a DAG with selection only at root S0",
        ));
    }
    if r.period.0 >= r.period.1
        || r.units.is_empty()
        || r.units.iter().flat_map(|u| &u.histories).any(|h| {
            h.time_id < r.period.0
                || u64::try_from(r.horizon)
                    .ok()
                    .and_then(|steps| h.time_id.checked_add(steps))
                    .is_none_or(|end| end >= r.period.1)
        })
        || r.functional.sequences().iter().flatten().any(|a| *a > 1)
    {
        return Err(RecalcRunError::Request(RecalcRequestCode::InvalidTemporalWindow).into());
    }
    // The panel is bounded by the caller's memory budget, not by a literal count.
    let histories: usize = r.units.iter().map(|u| u.histories.len()).sum();
    let identifiers = r.snapshot_id.len().saturating_add(r.initial_state_id.len());
    let bytes = u64::try_from(histories)
        .unwrap_or(u64::MAX)
        .saturating_mul(PANEL_BYTES_PER_HISTORY)
        .saturating_add(
            u64::try_from(r.units.len()).unwrap_or(u64::MAX).saturating_mul(PANEL_BYTES_PER_UNIT),
        )
        .saturating_add(u64::try_from(identifiers).unwrap_or(u64::MAX))
        .saturating_add(
            u64::try_from(joint_cells.unwrap_or(0))
                .unwrap_or(u64::MAX)
                .saturating_mul(JOINT_CELL_BYTES),
        );
    ctx.acquire_admission(0, bytes).map_err(|error| match error {
        antecedent_core::execution::AdmissionError::Cancelled => {
            RecalcRunError::Request(RecalcRequestCode::Cancelled).into()
        }
        _ => {
            TemporalRunError::from(RecalcRunError::Request(RecalcRequestCode::MemoryBudgetExceeded))
        }
    })
}
/// Bytes one history occupies across the request, the decoded panel and the fitted support.
const PANEL_BYTES_PER_HISTORY: u64 = 256;
/// Bytes one unit occupies across the request and the decoded panel.
const PANEL_BYTES_PER_UNIT: u64 = 128;
fn initial_law(r: &TemporalRequest) -> Result<InitialStateLaw, TemporalRunError> {
    Ok(InitialStateLaw::new(
        InitialStatePopulation::Target,
        r.initial_state_id.as_str(),
        vec![(0, r.initial_state[0]), (1, r.initial_state[1])],
    )?)
}
fn panel(r: &TemporalRequest) -> Result<TemporalUnitPanel, TemporalRunError> {
    Ok(TemporalUnitPanel::new(
        &r.snapshot_id,
        Some(
            r.units
                .iter()
                .map(|u| UnitHistories {
                    unit_id: u.unit_id,
                    histories: u
                        .histories
                        .iter()
                        .map(|h| SequenceHistory {
                            time_id: h.time_id,
                            s0: h.s0,
                            actions: h.actions.clone(),
                            covariates: h.covariates.clone(),
                            y: h.y,
                        })
                        .collect(),
                })
                .collect(),
        ),
    )?)
}
fn spec(r: &TemporalRequest) -> Result<TemporalSequenceSpec, TemporalRunError> {
    let mut graph = Admg::with_variables(
        u32::try_from(coordinate_count(r.horizon))
            .map_err(|_| RecalcRunError::Request(RecalcRequestCode::InvalidGraph))?,
    );
    for &(a, b) in &r.edges {
        graph
            .insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b))
            .map_err(|_| RecalcRunError::Request(RecalcRequestCode::InvalidGraph))?;
    }
    for &(a, b) in &r.bidirected {
        graph
            .insert_bidirected(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b))
            .map_err(|_| RecalcRunError::Request(RecalcRequestCode::InvalidGraph))?;
    }
    let diagram = SelectionDiagram::try_new(
        graph,
        r.selection_targets.iter().copied().map(v).collect::<Vec<_>>(),
    )
    .map_err(|_| RecalcRunError::Request(RecalcRequestCode::InvalidGraph))?;
    let coordinates = coordinate_names(r.horizon)
        .into_iter()
        .zip(0..)
        .map(|(name, raw)| ScenarioCoordinate {
            variable: v(raw),
            name: Arc::from(name),
            domain: VariableDomain::Binary,
            unit: None,
        })
        .collect::<Vec<_>>();
    TemporalSequenceSpec::try_new(
        r.horizon,
        TemporalSlots {
            baseline: vec![v(0)],
            covariates: (0..r.horizon)
                .map(|step| {
                    if step == 0 {
                        vec![]
                    } else {
                        vec![v(u32::try_from(2 * step).unwrap_or(u32::MAX))]
                    }
                })
                .collect(),
            actions: (0..r.horizon).map(action_variable).collect(),
            outcome: outcome_variable(r.horizon),
        },
        diagram,
        coordinates,
    )
    .map_err(|e| IoError::Refused { code: e.code, message: e.to_string() }.into())
}
fn catalog(r: &TemporalRequest) -> Result<EvidenceCatalog, TemporalRunError> {
    let source = EvidenceRegime::try_new(
        RegimeId::from_raw(0),
        RegimeKind::Observational,
        EvidenceKind::Available,
        [],
        [],
        (0..u32::try_from(coordinate_count(r.horizon)).unwrap_or(u32::MAX))
            .map(v)
            .collect::<Vec<_>>(),
        "source",
        DistributionAvailability::Joint,
    )
    .map_err(|_| RecalcRunError::Request(RecalcRequestCode::InvalidEvidence))?;
    let target = EvidenceRegime::try_new(
        RegimeId::from_raw(1),
        RegimeKind::Observational,
        EvidenceKind::Available,
        [],
        [],
        [v(0)],
        "target",
        DistributionAvailability::Joint,
    )
    .map_err(|_| RecalcRunError::Request(RecalcRequestCode::InvalidEvidence))?;
    let bindings = [
        (0, &r.snapshot_id, SamplingDesign::Clustered),
        (1, &r.initial_state_id, SamplingDesign::Unknown),
    ]
    .into_iter()
    .map(|(raw, snapshot, sampling)| RegimeBinding {
        dataset_identity: None,
        regime: RegimeId::from_raw(raw),
        snapshot_identity: Arc::from(snapshot.as_str()),
        schema_names: Arc::from([]),
        sampling,
        weights: None,
        dependence: if raw == 0 {
            DependenceGroup::LinkedUnits
        } else {
            DependenceGroup::UnknownDependence
        },
    })
    .collect::<Vec<_>>();
    EvidenceCatalog::try_new([], vec![source, target], bindings, None)
        .map_err(|_| RecalcRunError::Request(RecalcRequestCode::InvalidEvidence).into())
}
fn source_identity(r: &TemporalRequest) -> StageIdentity {
    Fields::new().text(&r.snapshot_id).wire(&r.period).wire(&r.units).identity("temporal.source")
}
/// Stage identities bind full history/unit ownership, window, lag alignment and initial law.
#[must_use]
pub fn temporal_request_identities(r: &TemporalRequest, ctx: &ExecutionContext) -> StageIdentities {
    let mut ids = StageIdentities::new();
    let mut edges = r.edges.clone();
    edges.sort_unstable();
    edges.dedup();
    let mut bidirected = r.bidirected.clone();
    bidirected.sort_unstable();
    bidirected.dedup();
    ids.set(
        Stage::Graph,
        Fields::new()
            .pairs(&edges)
            .pairs(&bidirected)
            .len(r.horizon)
            .bytes(&r.lag_alignment)
            .ids(&r.selection_targets)
            .identity("temporal.graph"),
    );
    let actions = (1..=r.horizon).map(|step| format!("A{step}")).collect::<Vec<_>>().join(",");
    ids.set(Stage::Query, id("temporal.source_query", &format!("joint(S0,Y)|do({actions})")));
    ids.set(Stage::Regime, id("temporal.regime", "whole.sequence.source0.target1"));
    ids.set(
        Stage::Evidence,
        id(
            "temporal.evidence",
            &format!(
                "source.joint0_{}.target.initial0.clustered.linked",
                coordinate_count(r.horizon) - 1
            ),
        ),
    );
    ids.set(Stage::SourcePopulation, id("temporal.population", "source"));
    ids.set(
        Stage::TargetPopulation,
        Fields::new().text(&r.initial_state_id).reals(&r.initial_state).identity("temporal.target"),
    );
    ids.set(Stage::DataSnapshot, source_identity(r));
    ids.set(
        Stage::RowDesign,
        Fields::new()
            .wire(&r.period)
            .wire(
                &r.units
                    .iter()
                    .map(|u| (u.unit_id, u.histories.iter().map(|h| h.time_id).collect::<Vec<_>>()))
                    .collect::<Vec<_>>(),
            )
            .identity("temporal.rows"),
    );
    ids.set(Stage::TreatmentGrid, Fields::new().wire(&r.functional).identity("temporal.actions"));
    ids.set(
        Stage::LearnerFoldsRng,
        Fields::new()
            .text("empirical.joint.whole.unit")
            .word(ctx.rng.master_seed())
            .identity("temporal.fit"),
    );
    ids.set(
        Stage::Utility,
        Fields::new().real(r.benefit_per_unit).real(r.cost).identity("temporal.utility"),
    );
    for (stage, label) in [
        (Stage::Identification, "checked.whole.sequence"),
        (Stage::ScoreArtifact, "retained.history.mechanisms"),
        (Stage::Law, "empirical.point.only"),
        (Stage::Decision, "named.functional.utility"),
    ] {
        ids.set(stage, id("temporal.stage", label));
    }
    ids
}
fn recomputed(plan: &RecalcPlan, stage: Stage) -> bool {
    matches!(plan.status(stage), Some(StageStatus::Recomputed { .. }))
}
fn record(recorder: &mut ReceiptRecorder, work: StaticWorkCounts) {
    for (counter, n) in [
        (Counter::FactorBuild, work.factor_builds),
        (Counter::ProgramCompilation, work.program_compilations),
        (Counter::ProviderBinding, work.provider_bindings),
        (Counter::FactorEvaluation, work.factor_evaluations),
        (Counter::Integration, work.integrations),
        (Counter::ProviderCall, work.provider_calls),
        (Counter::LawSummary, work.law_summaries),
    ] {
        recorder.record(counter, n);
    }
}
/// Named point answer with the executing shared plan and measured work receipt.
pub struct TemporalOutcome {
    /// Common stages/work/utility. Its scalar law is the declared named functional below.
    pub recalc: RecalcOutcome,
    /// Mean response or effect declaration, never inferred from a scalar placeholder.
    pub functional: TemporalFunctional,
    /// Whole-sequence means in request order (one response, or active/control).
    pub means: Vec<f64>,
}
struct Live {
    source: StageIdentity,
    panel: Arc<TemporalUnitPanel>,
    joint: Arc<ExactDiscreteLaw>,
    fits: BTreeMap<Vec<u32>, Arc<FittedSequenceHistory>>,
    prepared: BTreeMap<Vec<u32>, Arc<PreparedInitialShift>>,
    request: TemporalRequest,
    reports: Vec<TemporalInitialShiftReportWire>,
    means: Vec<f64>,
    law: LawValue,
    decision: DecisionValue,
    seed: u64,
}
/// Actual immutable checked mechanisms retained between calls.
pub struct TemporalSession {
    previous: StageIdentities,
    boundary: Boundary,
    live: Option<Live>,
}
impl Default for TemporalSession {
    fn default() -> Self {
        Self::new()
    }
}
impl TemporalSession {
    /// Empty executing in-process session.
    #[must_use]
    pub fn new() -> Self {
        Self { previous: StageIdentities::new(), boundary: Boundary::InProcess, live: None }
    }
    /// Portable flags do not supply mechanisms; only supplied raw histories can refit.
    #[must_use]
    pub fn resume(previous: StageIdentities, resume: ResumeContext) -> Self {
        Self {
            previous,
            boundary: Boundary::FreshProcess(ResumeContext {
                supplied_data: resume.supplied_data,
                ..ResumeContext::default()
            }),
            live: None,
        }
    }
    /// Last successful inputs.
    #[must_use]
    pub const fn identities(&self) -> &StageIdentities {
        &self.previous
    }
    /// Actual fit availability.
    #[must_use]
    pub const fn is_live(&self) -> bool {
        self.live.is_some()
    }
    /// Actual current execution boundary for receipt sealing.
    #[must_use]
    pub const fn boundary(&self) -> Boundary {
        self.boundary
    }
    /// Plan from actual retained state; target-law updates rebind checked support.
    #[must_use]
    pub fn plan(&self, r: &TemporalRequest, ctx: &ExecutionContext) -> RecalcPlan {
        RecalcPlan::plan(
            &self.previous,
            &temporal_request_identities(r, ctx),
            &RecalcCapabilities {
                retarget: RetargetSupport::NotDeclared,
                request: RequestSupport::OnGrid,
                boundary: self.boundary,
            },
        )
    }
    /// Borrow the actual retained empirical source factor.
    #[must_use]
    pub fn source_factor(&self) -> Option<&ExactDiscreteLaw> {
        self.live.as_ref().map(|l| l.joint.as_ref())
    }
    /// Borrow the sequence-specific mechanism fit.
    #[must_use]
    pub fn sequence_fit(&self, seq: &[u32]) -> Option<&FittedSequenceHistory> {
        self.live.as_ref()?.fits.get(seq).map(Arc::as_ref)
    }
    /// Export full unit/history lineage and actual checked reports under empirical point semantics.
    /// # Errors
    /// No actual fitted state or artifact encoding failure.
    pub fn export_result(&self) -> Result<Vec<u8>, TemporalRunError> {
        let l = self.live.as_ref().ok_or(RecalcRunError::NoLiveState(Stage::ScoreArtifact))?;
        Ok(TemporalRecalcArtifactWire::seal(
            l.request.clone(),
            l.seed,
            l.reports.clone(),
            l.law.ate,
        )?
        .export()?)
    }
    /// Measured original-source whole-unit interval, including paired effect arms.
    /// # Errors
    /// Missing checked state, `not_measured` protocol, source replay or stale evidence.
    pub fn dependent_interval(
        &self,
        config: &DependentIntervalConfig,
    ) -> Result<super::recalc_temporal_measured::CheckedMeasuredTemporal, TemporalRunError> {
        let live = self.live.as_ref().ok_or(RecalcRunError::NoLiveState(Stage::ScoreArtifact))?;
        super::recalc_temporal_measured::CheckedMeasuredTemporal::produce(
            self,
            config,
            &ExecutionContext::production_default(live.seed),
        )
    }

    /// Closed whole-unit interval candidate for internal acceptance/calibration.
    /// Both arms of an effect share each whole-unit draw. This produces an
    /// `not_measured` candidate and does not open the public dependent interval gate.
    /// # Errors
    /// Missing actual state, changed producing context, invalid configuration,
    /// cancellation or unsupported resampled histories.
    // doc(hidden): called by the python bindings and the calibration tests.
    #[doc(hidden)]
    pub fn candidate_interval_internal(
        &self,
        config: &DependentIntervalConfig,
        ctx: &ExecutionContext,
    ) -> Result<antecedent_estimate::temporal_dependent_interval::DependentInterval, TemporalRunError>
    {
        self.candidate_interval_replay(config, ctx)
    }

    pub(crate) fn candidate_interval_replay(
        &self,
        config: &DependentIntervalConfig,
        ctx: &ExecutionContext,
    ) -> Result<antecedent_estimate::temporal_dependent_interval::DependentInterval, TemporalRunError>
    {
        let live = self.live.as_ref().ok_or(RecalcRunError::NoLiveState(Stage::ScoreArtifact))?;
        if live.seed != ctx.rng.master_seed() {
            return Err(
                RecalcRunError::Request(RecalcRequestCode::TemporalArtifactSeedMismatch).into()
            );
        }
        if config.method
            == antecedent_estimate::temporal_dependent_interval::IntervalMethod::Studentized
        {
            return Ok(antecedent_estimate::temporal_dependent_interval::dependent_unit_interval(
                &live.panel,
                &studentized::CheckedStudentizedUnitDraw(CheckedUnitDraw { live, ctx }),
                config,
                ctx,
            )?);
        }
        if matches!(live.request.functional, TemporalFunctional::Response { .. }) {
            return Err(antecedent_estimate::EstimationError::refused_detail(
                antecedent_core::reason_code!("route_not_supported"),
                antecedent_core::reason_details::temporal_interval::RETIRED_RESPONSE_METHOD,
                "checked responses require studentized",
            )
            .into());
        }
        Ok(antecedent_estimate::temporal_dependent_interval::checked_paired_effect_interval(
            &live.panel,
            &CheckedUnitDraw { live, ctx },
            config,
            ctx,
        )?)
    }
}
struct CheckedUnitDraw<'a> {
    live: &'a Live,
    ctx: &'a ExecutionContext,
}
impl antecedent_estimate::temporal_dependent_interval::TemporalEstimator for CheckedUnitDraw<'_> {
    fn label(&self) -> &'static str {
        match self.live.request.functional {
            TemporalFunctional::Response { .. } => "checked_initial_shift_sequence_response",
            TemporalFunctional::Effect { .. } => "checked_initial_shift_paired_sequence_effect",
        }
    }
    fn estimate(&self, units: &[&UnitHistories]) -> Result<f64, EstimationError> {
        checked_unit_draw(self.live, units, self.ctx).map_err(|error| match error {
            TemporalRunError::Estimation(error) => error,
            error => EstimationError::refused(
                reason_code!("transport_support_failure"),
                error.to_string(),
            ),
        })
    }
}
fn checked_unit_draw(
    live: &Live,
    units: &[&UnitHistories],
    ctx: &ExecutionContext,
) -> Result<f64, TemporalRunError> {
    let joint = Arc::new(antecedent_estimate::temporal_history_fit::fit_binary_history_units(
        live.panel.snapshot_id(),
        units,
    )?);
    let mut sequences = live.request.functional.sequences();
    sequences.sort_unstable();
    sequences.dedup();
    let fits = FittedSequenceHistory::fit_many(units, &sequences)
        .into_iter()
        .map(|fit| (fit.sequence().to_vec(), Arc::new(fit)))
        .collect();
    let proof = &live
        .prepared
        .values()
        .next()
        .ok_or(RecalcRunError::NoLiveState(Stage::Identification))?
        .proof;
    let laws = data(&joint, ctx)?;
    let prepared = sequences
        .into_iter()
        .map(|seq| {
            let shift = prepare_shift(Arc::clone(proof), laws.clone(), &seq, ctx)?;
            Ok((seq, Arc::new(shift)))
        })
        .collect::<Result<BTreeMap<_, _>, TemporalRunError>>()?;
    let rebuilt = Rebuilt { panel: Arc::clone(&live.panel), joint, fits, prepared };
    Ok(evaluate(&live.request, &rebuilt, ctx)?.2.ate)
}
/// The exact-law data over the retained joint, materializing as many support rows as the joint
/// has cells under `ctx` (the cells [`validate`] admitted).
fn data(
    joint: &ExactDiscreteLaw,
    ctx: &ExecutionContext,
) -> Result<ExactTransportData, TemporalRunError> {
    let rows = antecedent_io::context_replay_bound(ctx, BASELINE_JOINT_CELLS, JOINT_CELL_BYTES);
    ExactTransportData::try_new(vec![joint.clone()], rows.max(1))
        .map_err(|_| RecalcRunError::Request(RecalcRequestCode::InvalidTemporalProvider).into())
}
struct PreparedInitialShift {
    proof: Arc<CheckedInitialShiftSource>,
    program: ExactEvaluationPlan,
}
fn prepare_shift(
    proof: Arc<CheckedInitialShiftSource>,
    laws: ExactTransportData,
    sequence: &[u32],
    ctx: &ExecutionContext,
) -> Result<PreparedInitialShift, TemporalRunError> {
    let request = Assignment::from_pairs(
        sequence
            .iter()
            .enumerate()
            .map(|(step, &action)| (action_variable(step), Value::f64(f64::from(action)))),
    );
    let program = ExactEvaluationPlan::compile(
        ExactEvaluationSpec {
            arena: proof.arena(),
            root: proof.root(),
            outcomes: Arc::from([v(0), outcome_variable(sequence.len())]),
            request,
            limits: evaluation_limits(ctx),
            tolerance: LawTolerance::default(),
        },
        laws,
        ctx,
    )
    .map_err(|error| antecedent_estimate::transport::refuse_eval(&error))?;
    Ok(PreparedInitialShift { proof, program })
}
fn fit_guard(r: &TemporalRequest, ctx: &ExecutionContext) -> Result<(), TemporalRunError> {
    let n = r
        .units
        .iter()
        .map(|u| u64::try_from(u.histories.len()).unwrap_or(u64::MAX))
        .fold(0_u64, u64::saturating_add);
    let bytes = n.saturating_mul(256).saturating_add(4096 * 256);
    if ctx.memory_limit_bytes().into_iter().any(|lim| bytes > lim) {
        return Err(RecalcRunError::Request(RecalcRequestCode::MemoryBudgetExceeded).into());
    }
    Ok(())
}
fn source_proof(
    r: &TemporalRequest,
    ctx: &ExecutionContext,
    recorder: &mut ReceiptRecorder,
) -> Result<Arc<CheckedInitialShiftSource>, TemporalRunError> {
    let proof = identify_initial_shift_source(&spec(r)?, &catalog(r)?, search_limits(ctx), ctx)
        .map_err(|error| match error {
            antecedent_identify::IdentificationError::UnsupportedQuery { .. } => IoError::Refused {
                code: reason_code!("route_not_supported"),
                message: error.to_string(),
            },
            antecedent_identify::IdentificationError::MissingEvidence { .. } => IoError::Refused {
                code: reason_code!("transport_missing_evidence"),
                message: error.to_string(),
            },
            other => IoError::from(other),
        })?;
    recorder.record(Counter::Identification, 1);
    Ok(Arc::new(proof))
}
struct Rebuilt {
    panel: Arc<TemporalUnitPanel>,
    joint: Arc<ExactDiscreteLaw>,
    fits: BTreeMap<Vec<u32>, Arc<FittedSequenceHistory>>,
    prepared: BTreeMap<Vec<u32>, Arc<PreparedInitialShift>>,
}
fn rebuild(
    held: Option<&Live>,
    r: &TemporalRequest,
    ctx: &ExecutionContext,
    plan: &RecalcPlan,
    recorder: &mut ReceiptRecorder,
) -> Result<Rebuilt, TemporalRunError> {
    fit_guard(r, ctx)?;
    let proof = if recomputed(plan, Stage::Identification) {
        source_proof(r, ctx, recorder)?
    } else {
        Arc::clone(
            &held
                .ok_or(RecalcRunError::NoLiveState(Stage::Identification))?
                .prepared
                .values()
                .next()
                .ok_or(RecalcRunError::NoLiveState(Stage::Identification))?
                .proof,
        )
    };
    let same = held.filter(|l| l.source == source_identity(r));
    let (built, work) = count_static_work(|| -> Result<Rebuilt, TemporalRunError> {
        let panel = match same {
            Some(l) => Arc::clone(&l.panel),
            None => Arc::new(panel(r)?),
        };
        let joint = match same {
            Some(l) => Arc::clone(&l.joint),
            None => Arc::new(fit_binary_history_joint(&panel)?),
        };
        let mut fits = same.map_or_else(BTreeMap::new, |l| l.fits.clone());
        let units = panel.units().iter().collect::<Vec<_>>();
        let mut missing = r.functional.sequences();
        missing.sort_unstable();
        missing.dedup();
        missing.retain(|seq| !fits.contains_key(seq));
        for fitted in FittedSequenceHistory::fit_many(&units, &missing) {
            fits.insert(fitted.sequence().to_vec(), Arc::new(fitted));
        }
        let laws = data(&joint, ctx)?;
        let mut prepared = BTreeMap::new();
        for seq in r.functional.sequences() {
            if prepared.contains_key(&seq) {
                continue;
            }
            let p = if let Some(existing) = same
                .and_then(|l| l.prepared.get(&seq))
                .filter(|_| !recomputed(plan, Stage::Identification))
            {
                Arc::clone(existing)
            } else {
                Arc::new(prepare_shift(Arc::clone(&proof), laws.clone(), &seq, ctx)?)
            };
            prepared.insert(seq, p);
        }
        Ok(Rebuilt { panel, joint, fits, prepared })
    });
    record(recorder, work);
    built
}
fn source_conditional_means(joint: &ExactDistribution) -> Result<[f64; 2], TemporalRunError> {
    let mut masses = [0.; 2];
    let mut totals = [0.; 2];
    for (atom, &probability) in joint.atoms.iter().zip(joint.probabilities.iter()) {
        let [Value::Float64(state), Value::Float64(outcome)] = atom.as_ref() else {
            return Err(refusal("temporal_initial_shift.invalid_source_joint"));
        };
        let index = match state.to_bits() {
            0 => 0,
            bits if bits == 1_f64.to_bits() => 1,
            _ => return Err(refusal("temporal_initial_shift.invalid_source_joint")),
        };
        masses[index] += probability;
        totals[index] += probability * outcome;
    }
    if masses.iter().any(|p| *p <= 0.) {
        return Err(EstimationError::refused_detail(
            reason_code!("transport_support_failure"),
            antecedent_core::reason_details::initial_state::SUPPORT_GAP,
            "every source S0 state must have positive intervention mass",
        )
        .into());
    }
    Ok([totals[0] / masses[0], totals[1] / masses[1]])
}
fn evaluate(
    r: &TemporalRequest,
    rebuilt: &Rebuilt,
    ctx: &ExecutionContext,
) -> Result<(Vec<f64>, Vec<TemporalInitialShiftReportWire>, LawValue), TemporalRunError> {
    let law = initial_law(r)?;
    let mut means = Vec::new();
    let mut reports = Vec::new();
    for seq in r.functional.sequences() {
        let fitted =
            rebuilt.fits.get(&seq).ok_or(RecalcRunError::NoLiveState(Stage::ScoreArtifact))?;
        let selected_mean =
            fitted.contributions(&law)?.iter().map(|c| c.mass * c.response).sum::<f64>();
        let prepared =
            rebuilt.prepared.get(&seq).ok_or(RecalcRunError::NoLiveState(Stage::Identification))?;
        let joint = prepared
            .program
            .evaluate(ctx)
            .map_err(|error| antecedent_estimate::transport::refuse_eval(&error))?;
        let conditional_means = source_conditional_means(&joint)?;
        let mean =
            r.initial_state[0] * conditional_means[0] + r.initial_state[1] * conditional_means[1];
        if (selected_mean - mean).abs() > 1e-10 {
            return Err(refusal("temporal_recalc.selected_history_binding_mismatch"));
        }
        means.push(mean);
        reports.push(TemporalInitialShiftReportWire {
            rule: INITIAL_SHIFT_SOURCE_RULE.into(),
            sequence: seq,
            source_proof: TemporalSourceIdProofWire {
                source_graph: antecedent_io::admg_to_wire(prepared.proof.graph())?,
                method: "general_id".into(),
                population: "source".into(),
                source_expression: antecedent_io::expr_wire::expr_arena_to_wire(
                    &prepared.proof.result().arena,
                )?,
                source_root: prepared.proof.result().estimands[0].functional.raw(),
                executable_expression: antecedent_io::expr_wire::expr_arena_to_wire(
                    prepared.proof.arena(),
                )?,
                executable_root: prepared.proof.root().raw(),
                derivation: prepared
                    .proof
                    .result()
                    .derivation
                    .steps
                    .iter()
                    .map(|s| (s.rule.to_string(), s.detail.to_string()))
                    .collect(),
            },
            source_joint: MzTransportPointWire::from_distribution(&joint),
            conditional_means,
            mean,
        });
    }
    let value = match r.functional {
        TemporalFunctional::Response { .. } => means[0],
        TemporalFunctional::Effect { .. } => means[0] - means[1],
    };
    Ok((means, reports, LawValue { ate: value, std_error: f64::NAN }))
}
/// Execute actual checked whole-sequence proofs and retained history mechanisms transactionally.
/// # Errors
/// Invalid data/window, unsupported history/horizon, failed proof, cancellation/memory,
/// unavailable raw state at a fresh boundary, or inconsistent executing receipt.
pub fn execute_temporal_with_receipt(
    session: &mut TemporalSession,
    r: &TemporalRequest,
    ctx: &ExecutionContext,
) -> Result<TemporalOutcome, TemporalRunError> {
    let (scoped, publication) = super::recalc_receipt::begin_recalc_publication(
        Some(ctx),
        crate::planner::lowered::ProgramCell::RecalculationTemporal,
        "antecedent.recalc_temporal.TemporalSession.execute",
    )?;
    publication.finish(execute_temporal(session, r, &scoped))
}

fn execute_temporal(
    session: &mut TemporalSession,
    r: &TemporalRequest,
    ctx: &ExecutionContext,
) -> Result<TemporalOutcome, TemporalRunError> {
    let _admitted = validate(r, ctx)?;
    initial_law(r)?;
    let requested = temporal_request_identities(r, ctx);
    let plan = session.plan(r, ctx);
    if !plan.is_executable() {
        return Err(RecalcRunError::Refused(Box::new(plan)).into());
    }
    let mut recorder = ReceiptRecorder::new();
    let held = session.live.as_ref();
    let rebuilt = if recomputed(&plan, Stage::ScoreArtifact) {
        rebuild(held, r, ctx, &plan, &mut recorder)?
    } else {
        let l = held.ok_or(RecalcRunError::NoLiveState(Stage::ScoreArtifact))?;
        Rebuilt {
            panel: Arc::clone(&l.panel),
            joint: Arc::clone(&l.joint),
            fits: l.fits.clone(),
            prepared: l.prepared.clone(),
        }
    };
    let (means, reports, law) = if recomputed(&plan, Stage::Law) {
        let (answer, work) = count_static_work(|| evaluate(r, &rebuilt, ctx));
        record(&mut recorder, work);
        answer?
    } else {
        let l = held.ok_or(RecalcRunError::NoLiveState(Stage::Law))?;
        (l.means.clone(), l.reports.clone(), l.law)
    };
    let decision = if recomputed(&plan, Stage::Decision) {
        decide(
            law,
            UtilitySpec { benefit_per_unit: r.benefit_per_unit, cost: r.cost },
            &mut recorder,
        )?
    } else {
        held.ok_or(RecalcRunError::NoLiveState(Stage::Decision))?.decision
    };
    let receipt = recorder.finish(&plan).map_err(RecalcRunError::from)?;
    session.live = Some(Live {
        source: source_identity(r),
        panel: rebuilt.panel,
        joint: rebuilt.joint,
        fits: rebuilt.fits,
        prepared: rebuilt.prepared,
        request: r.clone(),
        reports,
        means: means.clone(),
        law,
        decision,
        seed: ctx.rng.master_seed(),
    });
    session.previous = requested;
    session.boundary = Boundary::InProcess;
    Ok(TemporalOutcome {
        recalc: RecalcOutcome { plan, receipt, law, decision },
        functional: r.functional.clone(),
        means,
    })
}
/// Independently decode raw unit histories and rebuild checked proofs/mechanisms/points.
/// The returned receipt counts this fresh execution and grants no interval claim.
/// # Errors
/// Malformed artifact, producing-seed mismatch, checked/support failure or changed report.
pub fn consume_temporal_recalc_artifact(
    bytes: &[u8],
    ctx: &ExecutionContext,
) -> Result<(TemporalSession, TemporalOutcome), TemporalRunError> {
    let (scoped, _admission) = super::recalc_receipt::begin_recalc_publication(
        Some(ctx),
        crate::planner::lowered::ProgramCell::RecalculationTemporal,
        "antecedent.recalc_temporal.consume_temporal_result",
    )?;
    let wire = TemporalRecalcArtifactWire::decode_in(bytes, &scoped)?;
    if wire.seed != ctx.rng.master_seed() {
        return Err(RecalcRunError::Request(RecalcRequestCode::TemporalArtifactSeedMismatch).into());
    }
    let mut session = TemporalSession::new();
    let outcome = execute_temporal(&mut session, &wire.request, &scoped)?;
    let reports = &session.live.as_ref().ok_or(RecalcRunError::NoLiveState(Stage::Law))?.reports;
    if !wire.matches_reports(reports, outcome.recalc.law.ate)? {
        return Err(RecalcRunError::Request(RecalcRequestCode::TemporalArtifactMismatch).into());
    }
    Ok((session, outcome))
}
