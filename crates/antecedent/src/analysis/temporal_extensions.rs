//! Temporal extensions of the finite two-step sequence: the uncertain
//! pre-action state, the new-period refresh, and the unsupported dependent interval.
//!
//! * **Initial state** (`antecedent.transport.temporal_initial_state`, point only,
//!   supported): the target two-step mean marginalized over a finite **target**
//!   initial-state law, `sum_s0 P_target(s0) R(s0)`. A source law or a single state
//!   cannot answer it, and fixing the state is a different estimand with its own
//!   label. The result exports an independent artifact.
//! * **New-period refresh** (`antecedent.transport.temporal_new_period_refresh`,
//!   point only, supported): a held result is re-evaluated, never copied, on a
//!   replacement panel of a new period when the graph, horizon, lag alignment,
//!   intervention history, selection targets, regimes and proof are unchanged. Anything
//!   else is a typed invalidation. A stale interval never survives a refresh.
//! * **Dependent interval** (`antecedent.transport.temporal_dependent_interval`): the
//!   block-bootstrap interval of the temporal response, reported with the calibration slot
//!   of its coverage records (the measured route lives in `recalc_temporal_measured`).
use antecedent_core::reason_code;
use antecedent_estimate::temporal_dependent_interval::{
    DependentIntervalConfig, INTERVAL_MIN_REPLICATES, ObservedStateSequence,
    TEMPORAL_INTERVAL_TOO_FEW_UNITS, TEMPORAL_INTERVAL_UNSUPPORTED_HISTORY, TemporalEstimator,
    TemporalUnitPanel, UnitHistories,
};
use antecedent_estimate::temporal_initial_state::{
    FixedStateEffect, FixedStateQuery, InitialStateSpec, MarginalizedEffect, MarginalizedQuery,
};
use antecedent_estimate::temporal_refresh::{
    HeldTemporalResult, ObservationPeriod, RefreshReceipt, TEMPORAL_REFRESH_HORIZON,
    TemporalWindowIdentity, accept_refresh, refresh_held,
};
use antecedent_io::IoError;
use antecedent_io::period_refresh_artifact::{PeriodRefreshArtifactWire, PeriodRefreshReplay};
use antecedent_io::temporal_initial_state_artifact::{
    InitialStateReplay, PanelSummaryWire, TemporalInitialStateArtifactWire,
    TemporalInitialStateConsumeLimits, TemporalPremisesWire,
};
use antecedent_io::temporal_refresh_artifact::{
    RefreshInputs, RefreshReplay, TemporalRefreshArtifactWire, WindowIdentityWire, expected_receipt,
};
use std::collections::BTreeSet;

use crate::error::io_refused as refused;

/// Kind of the study-container node that holds the encoding.
const INITIAL_STATE_KIND: &str = "temporal-initial-state";

/// Kind of the study-container node that holds a temporal refresh encoding.
const REFRESH_KIND: &str = "temporal-refresh";

/// A declared observation window of a prepared result.
#[derive(Clone, Debug)]
pub struct TemporalWindow {
    /// Time horizon; a refreshable result has two.
    pub horizon: usize,
    /// Each coordinate name with the slice it is aligned to.
    pub lag_alignment: Vec<(String, u8)>,
    /// Ordered action label of each step.
    pub intervention_history: Vec<String>,
    /// Time-indexed selection targets.
    pub selection_targets: BTreeSet<String>,
    /// Half-open observation period.
    pub period: ObservationPeriod,
    /// Overrides the premises' graph id for this window (a changed graph).
    pub graph_id: Option<String>,
    /// Overrides the premises' proof id for this window (a changed proof).
    pub proof_id: Option<String>,
}

fn identity_for(
    premises: &TemporalPremisesWire,
    window: &TemporalWindow,
    panel: &TemporalUnitPanel,
    sequence: [u32; 2],
) -> Result<TemporalWindowIdentity, IoError> {
    if panel.horizon().is_some_and(|steps| steps != TEMPORAL_REFRESH_HORIZON) {
        return Err(refused(
            reason_code!("invalid_argument"),
            antecedent_core::reason_details::temporal_refresh::INVALID_REPLACEMENT,
            "a prepared result's panel must have the refreshable horizon of two",
        ));
    }
    let identity = TemporalWindowIdentity {
        graph_id: window.graph_id.clone().unwrap_or_else(|| premises.graph_id.clone()),
        horizon: window.horizon,
        lag_alignment: window.lag_alignment.clone(),
        intervention_history: window.intervention_history.clone(),
        selection_targets: window.selection_targets.clone(),
        regimes: BTreeSet::from([premises.source_regime.clone(), premises.target_regime.clone()]),
        period: window.period,
        unit_ids: panel.units().iter().map(|u| u.unit_id.to_string()).collect(),
        snapshot_id: panel.snapshot_id().to_owned(),
        proof_id: window.proof_id.clone().unwrap_or_else(|| premises.proof_id.clone()),
    };
    WindowIdentityWire::from_identity(&identity)
        .check_against(&PanelSummaryWire::from_panel(panel, sequence))?;
    Ok(identity)
}

/// What a refresh was made from, kept so it can be exported.
#[derive(Clone, Debug)]
struct RefreshLineage {
    old_identity: TemporalWindowIdentity,
    old_panel: TemporalUnitPanel,
    receipt: RefreshReceipt,
    interval_invalidated: bool,
    previous_value: f64,
    /// The products the refresh invalidated and the ones it reused, one entry per product.
    log: antecedent_state::InvalidationLog,
}

/// A prepared target-marginal initial-state result, with the window it is valid for.
#[derive(Clone, Debug)]
pub struct TemporalInitialState {
    premises: TemporalPremisesWire,
    sequence: [u32; 2],
    query: MarginalizedQuery,
    fixed_query: Option<FixedStateQuery>,
    panel: TemporalUnitPanel,
    marginalized: MarginalizedEffect,
    fixed: Option<FixedStateEffect>,
    identity: Option<TemporalWindowIdentity>,
    lineage: Option<RefreshLineage>,
}

/// The identity of one uncertain-initial-state evaluation: the premises (their wire), the
/// action sequence in order, the initial-state specification and the fixed state.
fn initial_state_question(
    premises: &TemporalPremisesWire,
    sequence: [u32; 2],
    spec: &InitialStateSpec,
    fixed_state: Option<u32>,
) -> [u8; 32] {
    use crate::analysis::supplied_identity::{Canonical, Declaration, Wire, variant};
    use antecedent_estimate::temporal_initial_state::InitialStatePopulation;

    struct SpecField<'a>(&'a InitialStateSpec);

    impl Canonical for SpecField<'_> {
        fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
            match self.0 {
                InitialStateSpec::Point(state) => {
                    variant(out, "point").word(u64::from(*state));
                }
                InitialStateSpec::Law(law) => {
                    variant(out, "law").text(match law.population() {
                        InitialStatePopulation::Source => "source",
                        InitialStatePopulation::Target => "target",
                    });
                    out.text(law.snapshot_id());
                    law.states().encode(out);
                }
            }
        }
    }

    let mut d = Declaration::new("antecedent.temporal_extensions.uncertain_initial_state.v2");
    d.field("premises", &Wire(premises))
        .field("sequence", &sequence[..])
        .field("spec", &SpecField(spec))
        .field("fixed_state", &fixed_state);
    d.finish()
}

impl TemporalInitialState {
    /// Evaluate the target-marginal sum on a panel.
    ///
    /// `fixed_state` additionally evaluates the fixed-state estimand, under its own
    /// label. `window` declares the observation window the result is valid for; it is
    /// required to refresh the result later.
    ///
    /// # Errors
    /// `transport_missing_evidence` / `initial_state.target_law_missing` for a point
    /// state or a source law; `transport_support_failure` /
    /// `initial_state.support_gap` for a state without history support;
    /// `invalid_argument` for malformed premises or a window that is not the panel's; the
    /// support refusal of `temporal.temporal_uncertain_initial_state` in a release build.
    #[deprecated(since = "3.1.0", note = "use prepare_in; removed in 4.0")]
    pub fn prepare(
        premises: TemporalPremisesWire,
        sequence: [u32; 2],
        spec: InitialStateSpec,
        fixed_state: Option<u32>,
        panel: TemporalUnitPanel,
        window: Option<&TemporalWindow>,
    ) -> Result<Self, IoError> {
        Self::prepare_in(
            premises,
            sequence,
            spec,
            fixed_state,
            panel,
            window,
            &crate::analysis::supplied_terminal::ambient_context(),
        )
    }

    /// [`Self::prepare`] under the execution context `ctx`.
    ///
    /// # Errors
    /// As [`Self::prepare`].
    pub fn prepare_in(
        premises: TemporalPremisesWire,
        sequence: [u32; 2],
        spec: InitialStateSpec,
        fixed_state: Option<u32>,
        panel: TemporalUnitPanel,
        window: Option<&TemporalWindow>,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Self, IoError> {
        let (scoped, publication) = crate::analysis::supplied_terminal::enter_family(
            ctx,
            crate::planner::lowered::ProgramCell::TemporalUncertainInitialState,
            "TemporalInitialState::prepare",
            initial_state_question(&premises, sequence, &spec, fixed_state),
        )
        .map_err(|error| refused(error.code(), error.detail, error.message()))?;
        publication.finish(antecedent_core::numerical_admission::with_context(&scoped, || {
            Self::evaluate_marginal(premises, sequence, spec, fixed_state, panel, window)
        }))
    }

    fn evaluate_marginal(
        premises: TemporalPremisesWire,
        sequence: [u32; 2],
        spec: InitialStateSpec,
        fixed_state: Option<u32>,
        panel: TemporalUnitPanel,
        window: Option<&TemporalWindow>,
    ) -> Result<Self, IoError> {
        premises.validate()?;
        let query = MarginalizedQuery::new(sequence, spec)?;
        let marginalized = query.effect(&panel)?;
        let fixed_query = fixed_state.map(|s0| FixedStateQuery { sequence: sequence.to_vec(), s0 });
        let fixed = fixed_query.as_ref().map(|q| q.effect(&panel)).transpose()?;
        let identity = match window {
            Some(w) => {
                let identity = identity_for(&premises, w, &panel, sequence)?;
                if identity.graph_id != premises.graph_id
                    || identity.proof_id != premises.proof_id
                    || identity.horizon != TEMPORAL_REFRESH_HORIZON
                {
                    return Err(refused(
                        reason_code!("invalid_argument"),
                        antecedent_core::reason_details::temporal_refresh::INVALID_REPLACEMENT,
                        "a prepared result's window must match its premises and a horizon of two",
                    ));
                }
                Some(identity)
            }
            None => None,
        };
        Ok(Self {
            premises,
            sequence,
            query,
            fixed_query,
            panel,
            marginalized,
            fixed,
            identity,
            lineage: None,
        })
    }

    /// The marginalized result.
    #[must_use]
    pub const fn marginalized(&self) -> &MarginalizedEffect {
        &self.marginalized
    }

    /// The fixed-state companion result, when one was requested.
    #[must_use]
    pub const fn fixed(&self) -> Option<&FixedStateEffect> {
        self.fixed.as_ref()
    }

    /// The action sequence.
    #[must_use]
    pub const fn sequence(&self) -> [u32; 2] {
        self.sequence
    }

    /// The premises.
    #[must_use]
    pub const fn premises(&self) -> &TemporalPremisesWire {
        &self.premises
    }

    /// The panel the value was evaluated on.
    #[must_use]
    pub const fn panel(&self) -> &TemporalUnitPanel {
        &self.panel
    }

    /// The window this result is valid for, when one was declared.
    #[must_use]
    pub const fn identity(&self) -> Option<&TemporalWindowIdentity> {
        self.identity.as_ref()
    }

    /// The receipt of the refresh that produced this result, if it was refreshed.
    #[must_use]
    pub fn receipt(&self) -> Option<&RefreshReceipt> {
        self.lineage.as_ref().map(|l| &l.receipt)
    }

    /// The value before the refresh that produced this result, if it was refreshed.
    #[must_use]
    pub fn previous_value(&self) -> Option<f64> {
        self.lineage.as_ref().map(|l| l.previous_value)
    }

    /// The invalidation log of the refresh that produced this result: one entry per prepared
    /// product that read a changed window factor (`None` for a result that was not refreshed).
    #[must_use]
    pub fn refresh_invalidations(&self) -> Option<&antecedent_state::InvalidationLog> {
        self.lineage.as_ref().map(|l| &l.log)
    }

    /// Whether the refresh that produced this result invalidated an old interval.
    #[must_use]
    pub fn interval_invalidated(&self) -> bool {
        self.lineage.as_ref().is_some_and(|l| l.interval_invalidated)
    }

    /// Export the independent initial-state artifact.
    ///
    /// # Errors
    /// An encoding failure.
    pub fn export(&self) -> Result<Vec<u8>, IoError> {
        TemporalInitialStateArtifactWire::checked(
            self.premises.clone(),
            self.sequence,
            &self.query,
            self.fixed_query.as_ref(),
            &self.panel,
        )?
        .export()
        .and_then(|bytes| crate::analysis::family_container::wrap(INITIAL_STATE_KIND, &bytes))
    }

    fn held(
        &self,
        interval_present: bool,
    ) -> Result<HeldTemporalResult<MarginalizedEffect>, IoError> {
        let identity = self.identity.clone().ok_or_else(|| {
            refused(
                reason_code!("invalid_argument"),
                antecedent_core::reason_details::temporal_refresh::WINDOW_MISSING,
                "the held result declared no observation window, so it has nothing to refresh",
            )
        })?;
        Ok(HeldTemporalResult { identity, value: self.marginalized.clone(), interval_present })
    }

    /// Refresh onto a replacement panel of a new period.
    ///
    /// The value is re-evaluated on the replacement, never copied; the refreshed
    /// result carries no interval, and the receipt records whether
    /// `interval_existed` for the old window.
    ///
    /// # Errors
    /// `invalid_argument` for a missing or invalid window; the typed
    /// `route_not_supported` / `temporal_refresh.*` invalidation when the proof is not
    /// reusable; the support refusals of the evaluation.
    pub fn refresh(
        &self,
        panel: TemporalUnitPanel,
        window: &TemporalWindow,
        interval_existed: bool,
    ) -> Result<Self, IoError> {
        let held = self.held(interval_existed)?;
        let new_identity = identity_for(&self.premises, window, &panel, self.sequence)?;
        let (refreshed, receipt) =
            refresh_held(&held, new_identity, |_| self.query.effect(&panel))?;
        let refreshed = accept_refresh(&held, &receipt, refreshed)?;
        let fixed = self.fixed_query.as_ref().map(|q| q.effect(&panel)).transpose()?;
        // The refresh moves the factors that differ between the two windows; the products
        // that read them are invalidated and the rest are reused. The mechanism is not
        // declared invariant across periods here, so a new period moves the model too.
        let mut log = antecedent_state::InvalidationLog::new();
        log.push_temporal_change(
            antecedent_core::StateVersion::from_raw(2),
            &crate::period_refresh::window_factor_changes(&held.identity, &refreshed.identity),
            false,
            "temporal initial-state refresh",
        );
        Ok(Self {
            premises: self.premises.clone(),
            sequence: self.sequence,
            query: self.query.clone(),
            fixed_query: self.fixed_query.clone(),
            panel,
            marginalized: refreshed.value,
            fixed,
            identity: Some(refreshed.identity),
            lineage: Some(RefreshLineage {
                old_identity: held.identity,
                old_panel: self.panel.clone(),
                receipt,
                interval_invalidated: interval_existed,
                previous_value: self.marginalized.value,
                log,
            }),
        })
    }

    /// Export the artifact of the refresh that produced this result.
    ///
    /// # Errors
    /// `invalid_argument` when this result was not produced by a refresh, or an
    /// encoding failure.
    pub fn export_refresh(&self) -> Result<Vec<u8>, IoError> {
        let (Some(lineage), Some(new_identity)) = (&self.lineage, &self.identity) else {
            return Err(refused(
                reason_code!("invalid_argument"),
                antecedent_core::reason_details::temporal_refresh::NO_REFRESH,
                "only a result produced by a refresh has a refresh artifact",
            ));
        };
        TemporalRefreshArtifactWire::checked(&RefreshInputs {
            premises: &self.premises,
            sequence: self.sequence,
            query: &self.query,
            old_identity: &lineage.old_identity,
            old_panel: &lineage.old_panel,
            new_identity,
            new_panel: &self.panel,
            interval_invalidated: lineage.interval_invalidated,
        })?
        .export()
        .and_then(|bytes| crate::analysis::family_container::wrap(REFRESH_KIND, &bytes))
    }

    /// The receipt a reusable refresh from this window to `new` would carry.
    #[must_use]
    pub fn expected_receipt(
        old: &TemporalWindowIdentity,
        new: &TemporalWindowIdentity,
        interval_invalidated: bool,
    ) -> RefreshReceipt {
        expected_receipt(old, new, interval_invalidated)
    }
}

/// Independently replay an initial-state artifact.
///
/// # Errors
/// Any seal, law, support, label, identity or value mismatch.
pub fn consume_temporal_initial_state_artifact(
    bytes: &[u8],
    limits: &TemporalInitialStateConsumeLimits,
) -> Result<(TemporalInitialStateArtifactWire, InitialStateReplay), IoError> {
    TemporalInitialStateArtifactWire::consume(
        &crate::analysis::family_container::unwrap(bytes, INITIAL_STATE_KIND)?,
        limits,
    )
}

/// Independently re-decide and replay a refresh artifact.
///
/// # Errors
/// Any seal, window, decision, receipt, interval or value mismatch.
pub fn consume_temporal_refresh_artifact(
    bytes: &[u8],
    limits: &TemporalInitialStateConsumeLimits,
) -> Result<(TemporalRefreshArtifactWire, RefreshReplay), IoError> {
    TemporalRefreshArtifactWire::consume(
        &crate::analysis::family_container::unwrap(bytes, REFRESH_KIND)?,
        limits,
    )
}

/// Independently recompute a period-refresh ledger from its retained blocks.
///
/// The consumer re-decides every period (extend or restart) with the window-survival rules,
/// refuses an overlapping period, a reused snapshot, and a row or block used twice, rebuilds
/// each block's digest, and recomputes the posterior and the least-squares fit from the rows
/// alone. A stored result the recomputation does not reproduce is refused.
///
/// # Errors
/// Any seal, prior, block, period, outcome or stored-result mismatch.
pub fn consume_period_refresh_artifact(
    bytes: &[u8],
) -> Result<(PeriodRefreshArtifactWire, PeriodRefreshReplay), IoError> {
    PeriodRefreshArtifactWire::consume(&crate::analysis::family_container::unwrap(
        bytes,
        crate::period_refresh::PERIOD_REFRESH_KIND,
    )?)
}

/// The estimand a dependent interval is requested for.
#[derive(Clone, Debug)]
pub enum IntervalEstimand {
    /// The two-step response over the panel's own observed initial-state law.
    Observed,
    /// The response with the initial state held fixed.
    FixedState(u32),
    /// The response marginalized over a target initial-state law.
    Marginalized(InitialStateSpec),
}

fn validate_interval_design(config: &DependentIntervalConfig, units: usize) -> Result<(), IoError> {
    let bad = |message: &str| IoError::Refused {
        code: reason_code!("invalid_argument"),
        message: message.to_owned(),
    };
    if config.replicates < INTERVAL_MIN_REPLICATES {
        return Err(bad("a dependent interval needs at least 20 replicates"));
    }
    if !(config.level > 0.0 && config.level < 1.0) {
        return Err(bad("the interval level must lie strictly between 0 and 1"));
    }
    if !(0.0..1.0).contains(&config.max_failed_fraction) {
        return Err(bad("the failed-replicate fraction must lie in [0, 1)"));
    }
    if units < config.min_units.max(2) {
        return Err(refused(
            reason_code!("too_few_clusters"),
            TEMPORAL_INTERVAL_TOO_FEW_UNITS,
            &format!("{units} repeated units, at least {} required", config.min_units.max(2)),
        ));
    }
    Ok(())
}

fn interval_estimator(
    sequence: [u32; 2],
    estimand: IntervalEstimand,
) -> Result<Box<dyn TemporalEstimator>, IoError> {
    Ok(match estimand {
        IntervalEstimand::Observed => {
            Box::new(ObservedStateSequence { sequence: sequence.to_vec() })
        }
        IntervalEstimand::FixedState(s0) => {
            Box::new(FixedStateQuery { sequence: sequence.to_vec(), s0 })
        }
        IntervalEstimand::Marginalized(spec) => Box::new(MarginalizedQuery::new(sequence, spec)?),
    })
}

/// A measured whole-unit studentized response at the exact validated scope.
/// The original panel/estimator is checked and replayed, then current scalar
/// calibration evidence is resolved by the native consumer.
/// # Errors
/// Invalid source/design, a `not_measured` method/target or absent/stale evidence.
///
/// The whole-unit interval is computed and measured outside the causal compiler. The compiled
/// `TemporalDependentInterval` program family runs the same candidate and measured consumer:
/// [`Study::compile_temporal_dependent_interval`](crate::analysis::execute::Study::compile_temporal_dependent_interval)
/// then `execute(ctx)`, whose run carries this measured inference unchanged. This entry runs
/// under the production context of `config.seed`; the compiled route runs under the caller's
/// context, and the resampling stream is seeded from `config.seed` in both.
#[deprecated(
    since = "3.1.0",
    note = "computes the whole-unit interval outside the causal compiler; use Study::compile_temporal_dependent_interval(TemporalDependentIntervalRequest::new(snapshot_id, units, sequence, estimand, config))?.execute(ctx), which runs the same candidate and measured consumer and returns this measured inference in MeasuredIntervalRun::measured (under the caller's context; the resampling stream is seeded from config.seed in both)"
)]
pub fn temporal_dependent_interval(
    snapshot_id: &str,
    units: Option<Vec<UnitHistories>>,
    sequence: [u32; 2],
    estimand: IntervalEstimand,
    config: &DependentIntervalConfig,
) -> Result<antecedent_io::measured_inference::MeasuredInference, IoError> {
    let ctx = antecedent_core::ExecutionContext::production_default(config.seed);
    measure_dependent_interval(snapshot_id, units, sequence, estimand, config, &ctx)
}

/// The measured whole-unit interval under `ctx`: the original candidate is built and its
/// artifact replayed by the native measured consumer. The deprecated direct entry (under the
/// production context of `config.seed`) and the compiled `TemporalDependentInterval` family
/// (under the caller's context) both run it; the resampling stream is seeded from `config.seed`
/// in both, so the context changes cancellation and admission, never a number.
pub(crate) fn measure_dependent_interval(
    snapshot_id: &str,
    units: Option<Vec<UnitHistories>>,
    sequence: [u32; 2],
    estimand: IntervalEstimand,
    config: &DependentIntervalConfig,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<antecedent_io::measured_inference::MeasuredInference, IoError> {
    let wire =
        temporal_dependent_interval_candidate(snapshot_id, units, sequence, estimand, config, ctx)?;
    antecedent_io::temporal_interval_artifact::TemporalIntervalArtifactWire::measure_kernel(
        &wire.export()?,
        &wire.seal,
        &antecedent_io::temporal_interval_artifact::TemporalIntervalConsumeLimits::default(),
        ctx,
    )
}

/// Validate original panel/design support without performing resampling.
/// # Errors
/// Invalid unit ownership, design, estimator declaration or unsupported history.
pub fn validate_temporal_dependent_interval(
    snapshot_id: &str,
    units: Option<Vec<UnitHistories>>,
    sequence: [u32; 2],
    estimand: IntervalEstimand,
    config: &DependentIntervalConfig,
) -> Result<(), IoError> {
    validated_interval(snapshot_id, units, sequence, estimand, config)?;
    Ok(())
}

fn validated_interval(
    snapshot_id: &str,
    units: Option<Vec<UnitHistories>>,
    sequence: [u32; 2],
    estimand: IntervalEstimand,
    config: &DependentIntervalConfig,
) -> Result<(TemporalUnitPanel, Box<dyn TemporalEstimator>), IoError> {
    if config.method
        != antecedent_estimate::temporal_dependent_interval::IntervalMethod::Studentized
    {
        return Err(refused(
            reason_code!("route_not_supported"),
            antecedent_core::reason_details::temporal_interval::RETIRED_METHOD,
            "direct intervals require studentized",
        ));
    }
    let panel = TemporalUnitPanel::new(snapshot_id, units)?;
    validate_interval_design(config, panel.unit_count())?;
    let estimator = interval_estimator(sequence, estimand)?;
    let all = panel.units().iter().collect::<Vec<_>>();
    estimator.estimate(&all).map_err(|error| {
        refused(
            reason_code!("route_not_supported"),
            TEMPORAL_INTERVAL_UNSUPPORTED_HISTORY,
            &format!("the original panel: {error}"),
        )
    })?;
    Ok((panel, estimator))
}

/// Prepare the original whole-unit candidate and independently replay its artifact.
/// Internal acceptance preparation only: no measured or released interval support.
///
/// # Errors
/// Original panel/design/history refusals or failed original engine/artifact replay.
// doc(hidden): called by the python bindings and the activation tests.
#[doc(hidden)]
pub fn temporal_dependent_interval_candidate(
    snapshot_id: &str,
    units: Option<Vec<UnitHistories>>,
    sequence: [u32; 2],
    estimand: IntervalEstimand,
    config: &DependentIntervalConfig,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<antecedent_io::temporal_interval_artifact::TemporalIntervalArtifactWire, IoError> {
    use antecedent_io::temporal_interval_artifact::{
        IntervalEstimatorWire, TemporalIntervalArtifactWire,
    };
    let wire = match &estimand {
        IntervalEstimand::Observed => IntervalEstimatorWire::observed(sequence),
        IntervalEstimand::FixedState(s0) => {
            IntervalEstimatorWire::fixed(&FixedStateQuery { sequence: sequence.to_vec(), s0: *s0 })
        }
        IntervalEstimand::Marginalized(spec) => IntervalEstimatorWire::marginalized(
            sequence,
            &MarginalizedQuery::new(sequence, spec.clone())?,
        ),
    };
    let (panel, _) = validated_interval(snapshot_id, units, sequence, estimand, config)?;
    let estimator = wire.to_estimator()?;
    let interval = antecedent_estimate::temporal_dependent_interval::dependent_unit_interval(
        &panel,
        &*estimator,
        config,
        ctx,
    )?;
    TemporalIntervalArtifactWire::checked(&panel, wire, config, &interval, None, ctx)
}

#[cfg(test)]
mod question_tests {
    use super::*;

    fn premises() -> TemporalPremisesWire {
        TemporalPremisesWire {
            initial_state_variable: "s".to_owned(),
            time_order: vec!["s".to_owned(), "a".to_owned()],
            source_regime: "src".to_owned(),
            target_regime: "tgt".to_owned(),
            graph_id: "g".to_owned(),
            proof_id: "p".to_owned(),
        }
    }

    #[test]
    fn the_initial_state_question_is_deterministic_and_binds_each_input() {
        let ask = |sequence: [u32; 2], state: u32, fixed: Option<u32>| {
            initial_state_question(&premises(), sequence, &InitialStateSpec::Point(state), fixed)
        };
        let base = ask([0, 1], 0, None);
        assert_eq!(base, ask([0, 1], 0, None));
        assert_ne!(base, ask([1, 0], 0, None));
        assert_ne!(base, ask([0, 1], 1, None));
        assert_ne!(base, ask([0, 1], 0, Some(0)));
        let mut other = premises();
        other.graph_id = "h".to_owned();
        assert_ne!(base, initial_state_question(&other, [0, 1], &InitialStateSpec::Point(0), None));
    }
}
