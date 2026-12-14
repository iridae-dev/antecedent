//! Lowering of the temporal cells: series effect, response and mediation on a
//! temporal DAG or class, temporal cross-world queries, multi-environment effects,
//! and panel effects and responses.
//!
//! Each cell lowers every layer from its own query:
//!
//! * layer one is the world-indexed target the query asks for: a pulse or
//!   sustained contrast at the query horizon for an effect, a dose-by-horizon
//!   surface for a response (one scheduled world per horizon for a single
//!   non-grid intervention), and one theorem-scoped mediation target per requested
//!   horizon for a mediation on a temporal DAG. The history window is the declared
//!   cap, or the planner's default resolved to the depth the retained
//!   identification unfolded, so the identity pins what the planner used. A query
//!   the target constructors cannot state as worlds lowers to its typed functional,
//!   keyed by the canonical digest of the query;
//! * layer two retains the identification preparation would compute; cross-world
//!   queries identify on each execution;
//! * layer three resamples the unit the study's sampling design declares (or the
//!   unit its modality implies), and splits a series with the declared embargo;
//! * layer five does not quote a design: each horizon or completion assembles its
//!   lagged design from the unfolded sample at execution.
//!
//! Mediation under a temporal ADMG or PAG identifies on its window at each execution.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_contract::ClaimKind;
use antecedent_core::{
    AssumptionSet, CausalQuery, CausalSchema, Conditioning, DoseTimeSurface, GraphFamily,
    HistoryWindow, InferenceSelection, InitialLaw, Intervention, InterventionContrast,
    InterventionWorld, LikelihoodModel, MediationQuery, ModelAssumptions, ObservationUnit,
    OrdinaryBayesianLikelihood, OutcomeQuantity, PartialIdentificationEnvelope, Prior,
    QuantityUnits, ResponseFunctional, ResponseQuery, ScientificTarget, ScientificTargetError,
    ScientificWorldId, TargetForm, TargetPopulation, TemporalEffectQuery, TemporalPolicy,
    TimeFrame, Value, VariableId, WorldAction, WorldBinding, WorldCollection,
};
use antecedent_data::TableView;

use super::LoweringContext;
use crate::accepted::GraphClass;
use crate::analysis::IdentificationCache;
use crate::analysis::builder::DataInput;
use crate::analysis::execute::{CheckedTemporalMediationOperation, RouteInput};
use crate::analysis::prepared::{
    CachedTemporalClassIdentification, CachedTemporalHorizonIdentification,
    CachedTemporalIdentification, conditional_class_proof_is_complete,
};
use crate::error::CausalError;
use crate::planner::lowered::{
    ClaimDemand, DesignShape, FunctionalKind, IdentificationLayer, LoweredParts, LoweredProgram,
    LoweringDepth, PhysicalLayer, ProblemTarget, ScientificProblem, UncertaintyReading,
    linear_gaussian_physical_operators, linear_gaussian_program_operators,
};
use crate::planner::statistical::{
    DeclaredProgram, FoldPlan, ModelRole, ModelSlot, PosteriorAlgorithm, PosteriorPlan,
    Realization, ResampleUnit, ResamplingMethod, ResamplingPlan, StatisticalProgram,
};

/// Prior of the joint block-weight posterior over a temporal response surface.
const JOINT_BLOCK_WEIGHT_PRIOR: &str = "dirichlet_block_weights(1)";
/// Backend of that posterior: weighted least squares of every horizon under shared block weights.
const JOINT_BLOCK_WEIGHT_BACKEND: &str = "temporal.response.block_weight_surface";
use crate::{EstimatorId, IdentifierId, InferenceMode, Study};

#[cfg(test)]
#[path = "temporal_tests.rs"]
mod tests;

const CONTROL_WORLD: u32 = 0;
const ACTIVE_WORLD: u32 = 1;
/// Observation unit of a single series: one lag window.
const SERIES_UNIT: &str = "lag_window";
/// Observation unit of a pooled panel or multi-environment fit: one unit's lag window.
const POOLED_UNIT: &str = "unit_lag_window";
/// Model family when the route record names no estimator.
const UNNAMED_ESTIMATOR: &str = "unnamed";
/// A discovery/estimation split is two contiguous windows.
const SPLIT_WINDOWS: usize = 2;

const DAG_DESIGN_AT_EXECUTION: &str =
    "the lagged adjustment design is assembled from the unfolded sample at execution";
const WINDOW_DESIGN_AT_EXECUTION: &str = "the lag-aligned window table of the unrolled temporal \
     ADMG is assembled from the series at execution; the discrete plug-in fits no design matrix";
const CLASS_DESIGN_AT_EXECUTION: &str =
    "each completion assembles its own lagged design from the unfolded sample at execution";
const RESPONSE_DESIGN_AT_EXECUTION: &str =
    "each horizon assembles its own lagged design from the unfolded sample at execution";
const MEDIATION_DESIGN_AT_EXECUTION: &str =
    "each horizon assembles its mediator and outcome designs from the unfolded sample at execution";
const CROSS_WORLD_DESIGN_AT_EXECUTION: &str =
    "the cross-world probe identifies and fits its mechanisms at execution";
/// Why a temporal cross-world route retains no identification: the probe did not identify.
const CROSS_WORLD_IDENTIFIES_PER_EXECUTION: &str = "the temporal cross-world probe did not identify at compile; execution identifies it and \
     reports the refusal";
/// Why a temporal ADMG mediation route retains no identification.
const WINDOW_MEDIATION_IDENTIFIES_PER_EXECUTION: &str =
    "mediation under a temporal ADMG or PAG identifies on its window at each execution";

/// Lower one cell of this family.
pub(super) fn lower(cx: &LoweringContext<'_>) -> Result<LoweredProgram, CausalError> {
    let Some(input) = cx.input else {
        return Err(not_temporal(cx));
    };
    match input {
        RouteInput::TemporalEffectDag { query, .. }
        | RouteInput::TemporalEffectClass { query, .. }
        | RouteInput::TemporalEffectAdmg { query, .. }
        | RouteInput::PanelTemporalEffectDag { query, .. }
        | RouteInput::PanelTemporalEffectClass { query, .. }
        | RouteInput::MultiEnvTemporalEffect { query, .. } => lower_effect(cx, query),
        RouteInput::TemporalResponseDag { query, .. }
        | RouteInput::TemporalResponseClass { query, .. }
        | RouteInput::TemporalResponseAdmg { query, .. }
        | RouteInput::PanelTemporalResponseDag { query, .. }
        | RouteInput::PanelTemporalResponseClass { query, .. } => lower_response(cx, query),
        RouteInput::TemporalMediationDag { query, .. }
        | RouteInput::TemporalMediationCpdag { query, .. } => lower_mediation(cx, query),
        RouteInput::TemporalMediationAdmg { query, .. }
        | RouteInput::TemporalMediationPag { query, .. } => lower_mediation_window(cx, query),
        RouteInput::TemporalCrossWorldDag { .. } | RouteInput::TemporalCrossWorldClass { .. } => {
            lower_cross_world(cx)
        }
        _ => Err(not_temporal(cx)),
    }
}

fn not_temporal(cx: &LoweringContext<'_>) -> CausalError {
    CausalError::Compile { message: format!("{} is not a temporal route cell", cx.cell.as_str()) }
}

// ---------------------------------------------------------------------------
// Production target builder
// ---------------------------------------------------------------------------

/// One temporal contrast `E[Y_h(active)] - E[Y_h(control)]` under a pulse or
/// sustained schedule, at one horizon, over one history window.
pub(crate) struct TemporalContrast<'a> {
    /// Control intervention on the treatment.
    pub(crate) control: &'a Intervention,
    /// Active intervention on the treatment.
    pub(crate) active: &'a Intervention,
    /// Outcome whose mean is contrasted.
    pub(crate) outcome: VariableId,
    /// Pulse or sustained schedule both worlds share.
    pub(crate) policy: &'a TemporalPolicy,
    /// Steps after the policy origin.
    pub(crate) horizon_steps: u32,
    /// Retained history: declared, or the planner's resolved cap.
    pub(crate) history: HistoryWindow,
    /// Population both worlds bind.
    pub(crate) population: &'a TargetPopulation,
    /// Effect modifiers the contrast is conditioned on. Empty for an unconditional effect.
    pub(crate) modifiers: &'a [VariableId],
    /// Units of the outcome.
    pub(crate) units: QuantityUnits,
    /// Observation unit label.
    pub(crate) unit: &'static str,
    /// Graph family the target is stated under.
    pub(crate) graph: GraphFamily,
    /// Assumptions the identification required.
    pub(crate) assumptions: AssumptionSet,
    /// Inference label. The target identity does not read it.
    pub(crate) inference: InferenceSelection,
}

impl<'a> TemporalContrast<'a> {
    /// The contrast `query` asks for over `history`, on one series under a
    /// temporal DAG, with no recorded assumptions.
    pub(crate) fn of_query(
        query: &'a TemporalEffectQuery,
        history: HistoryWindow,
        units: QuantityUnits,
    ) -> Self {
        Self {
            control: &query.control,
            active: &query.active,
            outcome: query.outcome,
            policy: &query.policy,
            horizon_steps: query.horizon_steps,
            history,
            population: &query.target_population,
            modifiers: &query.effect_modifiers,
            units,
            unit: SERIES_UNIT,
            graph: GraphFamily::TemporalDag,
            assumptions: AssumptionSet::new(),
            inference: InferenceSelection::Frequentist,
        }
    }
}

/// History retained by a temporal target: the declared cap, or the planner's
/// default resolved to the `planner_used` lags it unfolded.
pub(crate) const fn history_window(declared: Option<u32>, planner_used: u32) -> HistoryWindow {
    planned_history(declared, Some(planner_used))
}

const fn planned_history(declared: Option<u32>, planner_used: Option<u32>) -> HistoryWindow {
    match (declared, planner_used) {
        (Some(lags), _) => HistoryWindow::max_lag(lags),
        (None, Some(used)) => HistoryWindow::planner_default().resolve(used),
        (None, None) => HistoryWindow::planner_default(),
    }
}

/// The scientific target of one temporal contrast.
///
/// # Errors
///
/// The worlds are not a coherent contrast: a callback action, a schedule that
/// reaches outside the horizon, conditioning on the outcome, or interventions on
/// different coordinates.
pub(crate) fn temporal_contrast_target(
    spec: TemporalContrast<'_>,
) -> Result<ScientificTarget, CausalError> {
    contrast_target(spec).map_err(target_error)
}

/// The contrast a target asks for, when it asks for one.
pub(crate) fn target_contrast(target: &ScientificTarget) -> Option<&InterventionContrast> {
    match target.form() {
        TargetForm::Contrast(contrast) => Some(contrast),
        _ => None,
    }
}

/// Decision time, horizon, history and initial law the contrasted worlds share.
pub(crate) fn contrast_frame(contrast: &InterventionContrast) -> Option<&TimeFrame> {
    contrast.worlds().worlds().first().map(InterventionWorld::time)
}

/// Outcome quantity the contrasted worlds bind.
pub(crate) fn contrast_outcome(contrast: &InterventionContrast) -> Option<&OutcomeQuantity> {
    contrast.worlds().worlds().first().map(|world| world.binding().outcome())
}

fn contrast_target(spec: TemporalContrast<'_>) -> Result<ScientificTarget, ScientificTargetError> {
    let conditioning = if spec.modifiers.is_empty() {
        Conditioning::unconditional()
    } else {
        Conditioning::on(spec.modifiers.iter().copied())
    };
    let binding = WorldBinding::new(
        spec.population.clone(),
        ObservationUnit::new(spec.unit)?,
        OutcomeQuantity::mean(spec.outcome, spec.units)?,
        conditioning,
    )?;
    let time = TimeFrame::temporal(
        spec.horizon_steps,
        spec.history,
        InitialLaw::contemporaneous_observed(),
    )?;
    let control = scheduled_world(CONTROL_WORLD, spec.control, spec.policy, true, &binding, &time)?;
    let active = scheduled_world(ACTIVE_WORLD, spec.active, spec.policy, false, &binding, &time)?;
    let contrast = InterventionContrast::difference(
        WorldCollection::new([control, active])?,
        ScientificWorldId::from_raw(ACTIVE_WORLD),
        ScientificWorldId::from_raw(CONTROL_WORLD),
        ScientificWorldId::from_raw(CONTROL_WORLD),
    )?;
    Ok(ScientificTarget::new(
        TargetForm::Contrast(contrast),
        ModelAssumptions::new(spec.graph, spec.assumptions),
        spec.inference,
    ))
}

fn scheduled_world(
    raw: u32,
    intervention: &Intervention,
    policy: &TemporalPolicy,
    reference: bool,
    binding: &WorldBinding,
    time: &TimeFrame,
) -> Result<InterventionWorld, ScientificTargetError> {
    InterventionWorld::new(
        ScientificWorldId::from_raw(raw),
        WorldAction::schedule(intervention.clone(), policy.clone())?,
        reference,
        binding.clone(),
        time.clone(),
    )
}

/// A rectangular dose-by-horizon grid of hard-set doses under one schedule.
struct DoseTimeGrid<'a> {
    dose: VariableId,
    levels: &'a [f64],
    horizons: &'a [u32],
    policy: &'a TemporalPolicy,
    history: HistoryWindow,
}

fn dose_time_target(
    grid: &DoseTimeGrid<'_>,
    binding: &WorldBinding,
    assumptions: ModelAssumptions,
    inference: InferenceSelection,
) -> Result<ScientificTarget, ScientificTargetError> {
    let mut worlds = Vec::with_capacity(grid.levels.len() * grid.horizons.len());
    let mut cells = Vec::with_capacity(worlds.capacity());
    for &level in grid.levels {
        for &horizon in grid.horizons {
            let raw = u32::try_from(cells.len()).map_err(|_| {
                ScientificTargetError::NotADoseTimeGrid {
                    reason: antecedent_core::DoseGridFault::TooLarge,
                }
            })?;
            let id = ScientificWorldId::from_raw(raw);
            let time =
                TimeFrame::temporal(horizon, grid.history, InitialLaw::contemporaneous_observed())?;
            let action = WorldAction::schedule(
                Intervention::set(grid.dose, Value::f64(level)),
                grid.policy.clone(),
            )?;
            worlds.push(InterventionWorld::new(id, action, false, binding.clone(), time)?);
            cells.push(id);
        }
    }
    let surface = DoseTimeSurface::new(
        WorldCollection::new(worlds)?,
        grid.dose,
        grid.levels.iter().copied(),
        grid.horizons.iter().copied(),
        cells,
    )?;
    Ok(ScientificTarget::new(TargetForm::DoseTime(surface), assumptions, inference))
}

#[allow(clippy::needless_pass_by_value, reason = "Result::map_err consumes its error")]
fn target_error(error: ScientificTargetError) -> CausalError {
    CausalError::Compile { message: format!("temporal scientific target: {error}") }
}

// ---------------------------------------------------------------------------
// Cells
// ---------------------------------------------------------------------------

/// Pulse or sustained effect on one series, a panel, or several environments,
/// under a temporal DAG or class.
fn lower_effect(
    cx: &LoweringContext<'_>,
    query: &TemporalEffectQuery,
) -> Result<LoweredProgram, CausalError> {
    let identification = retained(cx)?;
    let dag = temporal_cache(&identification).and_then(|cache| cache.get(query.horizon_steps));
    let class = class_cache(&identification);
    let planner_used = match (dag, class) {
        (Some(entry), _) => Some(entry.indexer.history()),
        (None, Some(class)) => class_history(class, false),
        (None, None) => None,
    };
    let history = planned_history(query.max_history_lag, planner_used);
    let spec = TemporalContrast {
        unit: observation_unit(cx.study),
        graph: graph_family(cx.study),
        assumptions: dag.map_or_else(AssumptionSet::new, |entry| {
            entry.identification.required_assumptions.clone()
        }),
        inference: selection(cx.study),
        ..TemporalContrast::of_query(query, history, outcome_units(cx.study, query.outcome)?)
    };
    let target = match temporal_contrast_target(spec) {
        Ok(target) => {
            if !pins(&target, history, query.outcome) {
                return Err(CausalError::Compile {
                    message: "temporal contrast target does not pin the planner's history and \
                              outcome"
                        .into(),
                });
            }
            ProblemTarget::Target(target)
        }
        // The target constructors refuse the query as a contrast of two scheduled
        // worlds (a callback action, a schedule outside the horizon, a zero horizon);
        // it lowers to the typed contrast functional of this query.
        Err(_) => super::query_functional(
            cx.identity,
            FunctionalKind::InterventionContrast,
            Some(query.outcome),
        ),
    };
    let mut inputs = vec![query.treatment];
    inputs.extend(query.effect_modifiers.iter().copied());
    if let Some(entry) = dag {
        inputs.extend(adjustment_variables(entry)?);
    }
    let models = vec![slot(ModelRole::Outcome, estimator_family(cx), inputs, query.outcome)];
    let is_class = is_class(cx.study);
    assemble(
        cx,
        TemporalLowering {
            target,
            envelope: is_class && !class.is_some_and(class_point_identified),
            identification,
            models,
            claim: ClaimKind::Point,
            width: if cx.study.graph.class() == GraphClass::TemporalAdmg {
                WINDOW_DESIGN_AT_EXECUTION
            } else if is_class {
                CLASS_DESIGN_AT_EXECUTION
            } else {
                DAG_DESIGN_AT_EXECUTION
            },
        },
    )
}

/// Dose-by-horizon response on one series or a panel, under a temporal DAG or class.
fn lower_response(
    cx: &LoweringContext<'_>,
    query: &ResponseQuery,
) -> Result<LoweredProgram, CausalError> {
    let identification = retained(cx)?;
    let dag = temporal_cache(&identification);
    let class = class_cache(&identification);
    let planner_used = match (dag, class) {
        (Some(cache), _) => cache.by_horizon.iter().map(|entry| entry.indexer.history()).max(),
        (None, Some(class)) => class_history(class, true),
        (None, None) => None,
    };
    let declared = query.temporal.as_ref().and_then(|temporal| temporal.max_history_lag);
    let history = planned_history(declared, planner_used);
    let assumptions = dag
        .and_then(|cache| cache.by_horizon.first())
        .map_or_else(AssumptionSet::new, |entry| entry.identification.required_assumptions.clone());
    let target = response_target(cx, query, history, assumptions)?;
    let pair = query.functional.primary_pair();
    let mut inputs: Vec<VariableId> = pair.map(|(treatment, _)| treatment).into_iter().collect();
    if let Some(cache) = dag {
        for entry in cache.by_horizon.iter() {
            inputs.extend(adjustment_variables(entry)?);
        }
    }
    let models = pair
        .map(|(_, outcome)| slot(ModelRole::Outcome, estimator_family(cx), inputs, outcome))
        .into_iter()
        .collect();
    let is_class = is_class(cx.study);
    assemble(
        cx,
        TemporalLowering {
            target,
            envelope: is_class && !class.is_some_and(class_point_identified),
            identification,
            models,
            claim: ClaimKind::Response,
            width: if is_class { CLASS_DESIGN_AT_EXECUTION } else { RESPONSE_DESIGN_AT_EXECUTION },
        },
    )
}

/// Natural or controlled mediation on one series, under a temporal DAG or CPDAG.
fn lower_mediation(
    cx: &LoweringContext<'_>,
    query: &MediationQuery,
) -> Result<LoweredProgram, CausalError> {
    let identification = retained(cx)?;
    let dag = temporal_cache(&identification);
    let class = class_cache(&identification);
    let functional =
        super::query_functional(cx.identity, FunctionalKind::PathSpecific, Some(query.outcome));
    // One theorem target per requested horizon. A class has one target per completion
    // and horizon, and lowers to the typed path-specific functional of the query.
    let target = match dag {
        Some(cache) if !cache.by_horizon.is_empty() => {
            CheckedTemporalMediationOperation::theorem_targets(
                query,
                schema_of(cx.study),
                cache
                    .by_horizon
                    .iter()
                    .map(|entry| (entry.horizon, &entry.identification, &entry.indexer)),
                selection(cx.study),
            )
            .ok()
            .and_then(horizon_targets)
            .unwrap_or(functional)
        }
        _ => functional,
    };
    let mut adjustment = Vec::new();
    if let Some(cache) = dag {
        for entry in cache.by_horizon.iter() {
            adjustment.extend(adjustment_variables(entry)?);
        }
    }
    let family = estimator_family(cx);
    let mut outcome_inputs = vec![query.treatment];
    outcome_inputs.extend(query.mediators.iter().copied());
    outcome_inputs.extend(adjustment.iter().copied());
    let mut models = vec![slot(ModelRole::Outcome, family, outcome_inputs, query.outcome)];
    for &mediator in query.mediators.iter() {
        let mut inputs = vec![query.treatment];
        inputs.extend(adjustment.iter().copied());
        models.push(slot(ModelRole::Mediator, family, inputs, mediator));
    }
    let is_class = is_class(cx.study);
    assemble(
        cx,
        TemporalLowering {
            target,
            envelope: is_class && !class.is_some_and(class_point_identified),
            identification,
            models,
            claim: ClaimKind::Point,
            width: if is_class { CLASS_DESIGN_AT_EXECUTION } else { MEDIATION_DESIGN_AT_EXECUTION },
        },
    )
}

/// Identification of the window, retained with the program when it identifies at compile.
/// A proof the plan was offered from an earlier compile of the same study is kept, not derived again.
/// A window that does not identify is left to execution, which reports the refusal.
fn window_identification(cx: &LoweringContext<'_>) -> Result<IdentificationLayer, CausalError> {
    let offered = super::retained_execution_proof(cx.plan, || cx.identity.retention_key())
        .filter(|proof| {
            matches!(
                proof,
                crate::planner::lowered::RetainedExecutionProof::Admg(_)
                    | crate::planner::lowered::RetainedExecutionProof::Pag { .. }
            )
        })
        .cloned();
    let window = match offered {
        Some(window) => Some(window),
        None => cx.study.retain_window_mediation_identification(cx.plan, cx.ctx)?,
    };
    let retained = window.and_then(|window| {
        super::RetainedIdentification::new(None, Vec::new(), cx.identity.retention_key())
            .ok()
            .map(|retained| retained.with_execution_proof(window))
    });
    Ok(match retained {
        Some(retained) => IdentificationLayer::Retained(Arc::new(retained)),
        None => {
            IdentificationLayer::PerExecution { reason: WINDOW_MEDIATION_IDENTIFIES_PER_EXECUTION }
        }
    })
}

/// Identification of the cross-world probe, retained with the program when it identifies at
/// compile; a proof offered from an earlier compile of the same study is kept, not derived again. A probe that does not identify is left to execution, which reports the refusal.
fn cross_world_identification(
    cx: &LoweringContext<'_>,
) -> Result<IdentificationLayer, CausalError> {
    let offered = super::retained_execution_proof(cx.plan, || cx.identity.retention_key())
        .filter(|proof| {
            matches!(
                proof,
                crate::planner::lowered::RetainedExecutionProof::CrossWorld { .. }
                    | crate::planner::lowered::RetainedExecutionProof::CrossWorldClass { .. }
            )
        })
        .cloned();
    let proof = match offered {
        Some(proof) => Some(proof),
        None => cx.study.retain_cross_world_identification(cx.plan, cx.ctx)?,
    };
    let retained = proof.and_then(|proof| {
        super::RetainedIdentification::new(None, Vec::new(), cx.identity.retention_key())
            .ok()
            .map(|retained| retained.with_execution_proof(proof))
    });
    Ok(match retained {
        Some(retained) => IdentificationLayer::Retained(Arc::new(retained)),
        None => IdentificationLayer::PerExecution { reason: CROSS_WORLD_IDENTIFIES_PER_EXECUTION },
    })
}

/// Natural mediation on one series under a temporal ADMG or PAG: identified on the unrolled
/// or unfolded window at each execution, estimated by the discrete plug-in on the lag-aligned
/// window table.
fn lower_mediation_window(
    cx: &LoweringContext<'_>,
    query: &MediationQuery,
) -> Result<LoweredProgram, CausalError> {
    let mut outcome_inputs = vec![query.treatment];
    outcome_inputs.extend(query.mediators.iter().copied());
    let family = estimator_family(cx);
    let mut models = vec![slot(ModelRole::Outcome, family, outcome_inputs, query.outcome)];
    for &mediator in query.mediators.iter() {
        models.push(slot(ModelRole::Mediator, family, vec![query.treatment], mediator));
    }
    assemble(
        cx,
        TemporalLowering {
            target: super::query_functional(
                cx.identity,
                FunctionalKind::PathSpecific,
                Some(query.outcome),
            ),
            envelope: is_class(cx.study),
            identification: window_identification(cx)?,
            models,
            claim: ClaimKind::Point,
            width: WINDOW_DESIGN_AT_EXECUTION,
        },
    )
}

/// Unit counterfactual, nested counterfactual, path-specific effect or
/// interventional law on one series, under a temporal DAG or class.
fn lower_cross_world(cx: &LoweringContext<'_>) -> Result<LoweredProgram, CausalError> {
    let (kind, outcome) = match &cx.study.query {
        CausalQuery::NestedCounterfactual(query) => {
            (FunctionalKind::PathSpecific, Some(query.outcome))
        }
        CausalQuery::PathSpecific(query) => (FunctionalKind::PathSpecific, Some(query.outcome)),
        CausalQuery::Counterfactual(query) => {
            (FunctionalKind::Counterfactual, query.outcomes.first().copied())
        }
        CausalQuery::Distribution(query) => {
            (FunctionalKind::InterventionalDistribution, query.outcomes.first().copied())
        }
        _ => return Err(not_temporal(cx)),
    };
    let models = outcome
        .map(|outcome| {
            let inputs = cx
                .plan
                .logical
                .record
                .query_variables
                .iter()
                .copied()
                .filter(|variable| *variable != outcome)
                .collect();
            slot(ModelRole::Outcome, estimator_family(cx), inputs, outcome)
        })
        .into_iter()
        .collect();
    assemble(
        cx,
        TemporalLowering {
            target: super::query_functional(cx.identity, kind, outcome),
            envelope: is_class(cx.study),
            identification: cross_world_identification(cx)?,
            models,
            claim: ClaimKind::Point,
            width: CROSS_WORLD_DESIGN_AT_EXECUTION,
        },
    )
}

// ---------------------------------------------------------------------------
// Shared assembly
// ---------------------------------------------------------------------------

/// What a cell lowers before the shared layers are assembled.
struct TemporalLowering {
    target: ProblemTarget,
    identification: IdentificationLayer,
    models: Vec<ModelSlot>,
    /// The answer is an identified set over the class's completions.
    envelope: bool,
    /// Claim kind of a point-identified answer.
    claim: ClaimKind,
    /// Why no design width is quoted at compile.
    width: &'static str,
}

/// The operators every temporal cell runs: the read, fit and intervention of the linear
/// route, and the shared history operators the temporal program executes over its declared
/// cadence, horizon and initial law (`antecedent_model::history_operators::HistoryProgram`):
/// one history scan, the sequential regression, the action timing and policy evaluation, the
/// transition scan, and the trajectory reduction. A cell does not carry its own scan.
fn temporal_program_operators() -> Result<Vec<antecedent_core::Operator>, CausalError> {
    use antecedent_model::history_operators::HistoryOperatorKind as Kind;
    let mut operators = linear_gaussian_program_operators()?;
    for kind in [
        Kind::HistoryConstruction,
        Kind::SequentialRegression,
        Kind::ActionTiming,
        Kind::PolicyEvaluation,
        Kind::Transition,
        Kind::TrajectoryReduction,
    ] {
        operators.push(
            kind.operator().map_err(|error| CausalError::Compile { message: error.to_string() })?,
        );
    }
    Ok(operators)
}

fn assemble(
    cx: &LoweringContext<'_>,
    parts: TemporalLowering,
) -> Result<LoweredProgram, CausalError> {
    let study = cx.study;
    let plan = cx.plan;
    let record = &plan.logical.record;
    let identifier =
        record.identifier.as_deref().and_then(|name| name.parse::<IdentifierId>().ok());
    let estimator = recorded_estimator(cx);
    let design = DesignShape::not_design_based(parts.width);
    let mut statistical = StatisticalProgram::declared(DeclaredProgram {
        identifier,
        estimator,
        inference: &study.settings.inference,
        bootstrap_replicates: study.settings.bootstrap_replicates,
        sampling_design: study.declared.sampling_design,
        design,
        operators: temporal_program_operators()?,
    })?;
    statistical.models = Arc::from(parts.models);
    statistical.folds = fold_plan(study);
    statistical.resampling = resampling_plan(study);
    if let (true, InferenceMode::Bayesian(config)) =
        (study.settings.retain_joint_horizons, &study.settings.inference)
    {
        // The joint block-weight posterior over the whole surface replaces the per-horizon
        // conjugate fits: one Exp(1) weight per block of consecutive times, shared by every
        // horizon, per draw.
        let declaration = |error: antecedent_core::DeclarationError| CausalError::Compile {
            message: error.to_string(),
        };
        let prior = Prior::new(JOINT_BLOCK_WEIGHT_PRIOR).map_err(declaration)?;
        let likelihood = LikelihoodModel::new(JOINT_BLOCK_WEIGHT_BACKEND).map_err(declaration)?;
        statistical.realization =
            Realization::Bayesian(OrdinaryBayesianLikelihood::new(likelihood, prior.clone()));
        statistical.posterior = Some(PosteriorPlan {
            algorithm: PosteriorAlgorithm::BayesianBootstrap,
            draws: config.n_draws,
            prior,
        });
        statistical.resampling = None;
    }
    let bayesian = matches!(study.settings.inference, InferenceMode::Bayesian(_));
    if parts.envelope && !bayesian {
        statistical.realization = Realization::Envelope(
            PartialIdentificationEnvelope::new(estimator_family(cx))
                .map_err(|error| CausalError::Compile { message: error.to_string() })?,
        );
    }
    let physical = PhysicalLayer {
        operators: Arc::from(linear_gaussian_physical_operators(
            plan,
            statistical.resampling.is_some(),
        )?),
        design,
    };
    let (uncertainty, kind) = match (parts.envelope, bayesian) {
        (true, true) => (UncertaintyReading::Posterior, ClaimKind::Mixture),
        (false, true) => (UncertaintyReading::Posterior, parts.claim),
        (true, false) => (UncertaintyReading::Envelope, ClaimKind::Bounds),
        // The dependence-honest temporal fits publish no analytic standard error (the iid
        // one ignores the serial dependence), so their sampling law is the block bootstrap:
        // a study that asks for no replicates declares a point claim, not a sampling one.
        (false, false) if statistical.resampling.is_none() && bootstrap_only(estimator) => {
            (UncertaintyReading::None, parts.claim)
        }
        (false, false) => (UncertaintyReading::Sampling, parts.claim),
    };
    let claim = ClaimDemand { uncertainty, kind: Some(kind) };
    let scientific = ScientificProblem {
        runtime_query: cx.identity.has_runtime_callback().then(|| study.query.clone()),
        identity_scope: if cx.identity.has_runtime_callback() {
            crate::planner::lowered::ProgramIdentityScope::RuntimeCallbackDeclarationOnly
        } else {
            crate::planner::lowered::ProgramIdentityScope::Semantic
        },
        target: parts.target,
        plan_id: Arc::clone(&record.plan_id),
        data: record.data_classification,
        graph_class: study.graph.class().as_str(),
        query_variables: Arc::clone(&record.query_variables),
        source_digest: None,
        support_coordinate: crate::analysis::contract::matrix_coordinate(study).map(Arc::from),
        supported: matches!(study.support_status(), Some(crate::support::CellStatus::Supported)),
        support_status: study.support_status,
    };
    let evidence = super::decision::evidence_program(cx, None, &statistical)?;
    Ok(LoweredParts {
        cell: cx.cell,
        depth: LoweringDepth::Complete,
        scientific,
        identification: parts.identification,
        statistical,
        evidence,
        physical,
        claim,
    }
    .finish())
}

/// Identification preparation would compute, retained with the program.
///
/// A refusal at compile is not raised here: the program defers, and preparation
/// identifies again and reports the same refusal it always reported.
fn retained(cx: &LoweringContext<'_>) -> Result<IdentificationLayer, CausalError> {
    match super::retain_identification(cx, None) {
        Ok(layer) => Ok(layer),
        Err(error @ (CausalError::Cancelled { .. } | CausalError::Resource { .. })) => Err(error),
        Err(_) => Ok(super::identification_refused_at_compile()),
    }
}

fn caches(layer: &IdentificationLayer) -> &[IdentificationCache] {
    match layer {
        IdentificationLayer::Retained(retained) => retained.caches(),
        IdentificationLayer::Deferred { .. }
        | IdentificationLayer::PerExecution { .. }
        | IdentificationLayer::NonGraphical(_)
        | IdentificationLayer::NotClaimed { .. } => &[],
    }
}

fn temporal_cache(layer: &IdentificationLayer) -> Option<&CachedTemporalIdentification> {
    caches(layer).iter().find_map(|cache| match cache {
        IdentificationCache::Temporal(cache) => Some(&**cache),
        _ => None,
    })
}

fn class_cache(layer: &IdentificationLayer) -> Option<&CachedTemporalClassIdentification> {
    caches(layer).iter().find_map(|cache| cache.temporal_class_cache().map(|cache| &**cache))
}

/// Deepest history any completion unfolded, over the effect envelope and, when
/// `per_horizon`, every horizon's certificate.
fn class_history(class: &CachedTemporalClassIdentification, per_horizon: bool) -> Option<u32> {
    let horizons = class.by_horizon.iter().filter(|_| per_horizon).map(|(_, envelope)| envelope);
    std::iter::once(&class.envelope)
        .chain(horizons)
        .flat_map(|envelope| {
            envelope.indexers.iter().map(antecedent_core::TemporalIndexer::history)
        })
        .max()
}

/// Every completion identifies by the same adjustment, so the class answer is a point.
fn class_point_identified(class: &CachedTemporalClassIdentification) -> bool {
    conditional_class_proof_is_complete(&class.envelope.envelope)
}

/// Variables of a horizon's lagged adjustment set.
fn adjustment_variables(
    entry: &CachedTemporalHorizonIdentification,
) -> Result<Vec<VariableId>, CausalError> {
    entry
        .estimand
        .adjustment_set
        .iter()
        .map(|dense| -> Result<VariableId, CausalError> {
            Ok(entry.indexer.key_of(dense.raw())?.variable)
        })
        .collect()
}

/// Whether a built contrast states `history` and `outcome`.
fn pins(target: &ScientificTarget, history: HistoryWindow, outcome: VariableId) -> bool {
    target_contrast(target).is_some_and(|contrast| {
        contrast_frame(contrast).and_then(TimeFrame::history) == Some(history)
            && contrast_outcome(contrast).map(OutcomeQuantity::outcome) == Some(outcome)
    })
}

/// One target per horizon, or the single target of a one-horizon request.
fn horizon_targets(targets: Vec<ScientificTarget>) -> Option<ProblemTarget> {
    match targets.len() {
        0 => None,
        1 => targets.into_iter().next().map(ProblemTarget::Target),
        _ => Some(ProblemTarget::Targets(Arc::from(targets))),
    }
}

/// The dose-by-horizon surface a response asks for; one scheduled world per horizon
/// for a single intervention that is not a hard-set grid (a shift, a soft or
/// stochastic action); otherwise its typed functional (a derivative, a joint or
/// callback action), keyed by the query.
fn response_target(
    cx: &LoweringContext<'_>,
    query: &ResponseQuery,
    history: HistoryWindow,
    assumptions: AssumptionSet,
) -> Result<ProblemTarget, CausalError> {
    let kind = match query.functional {
        ResponseFunctional::AverageDerivative { .. }
        | ResponseFunctional::PointDerivative { .. }
        | ResponseFunctional::DirectionalDerivative { .. }
        | ResponseFunctional::Jacobian { .. } => FunctionalKind::ResponseDerivative,
        ResponseFunctional::MeanCurve { .. } | ResponseFunctional::InterventionResponse { .. } => {
            FunctionalKind::InterventionalDistribution
        }
    };
    let functional = super::query_functional(
        cx.identity,
        kind,
        query.functional.primary_pair().map(|(_, outcome)| outcome),
    );
    let Some(temporal) = query.temporal.as_ref() else {
        return Ok(functional);
    };
    let Some((dose, outcome, levels)) = response_grid(&query.functional) else {
        return Ok(per_horizon_response(cx, query, history, assumptions).unwrap_or(functional));
    };
    let units = outcome_units(cx.study, outcome)?;
    let grid = DoseTimeGrid {
        dose,
        levels: &levels,
        horizons: &temporal.horizons,
        policy: &temporal.policy,
        history,
    };
    let built = ObservationUnit::new(observation_unit(cx.study))
        .and_then(|unit| {
            WorldBinding::new(
                query.target_population.clone(),
                unit,
                OutcomeQuantity::new(outcome, query.outcome_functional.clone(), units)?,
                Conditioning::unconditional(),
            )
        })
        .and_then(|binding| {
            dose_time_target(
                &grid,
                &binding,
                ModelAssumptions::new(graph_family(cx.study), assumptions),
                selection(cx.study),
            )
        });
    Ok(built.map_or(functional, ProblemTarget::Target))
}

/// One scheduled world per requested horizon for an intervention response that sets one
/// non-grid action; `None` when the response is not that, or the worlds are refused.
fn per_horizon_response(
    cx: &LoweringContext<'_>,
    query: &ResponseQuery,
    history: HistoryWindow,
    assumptions: AssumptionSet,
) -> Option<ProblemTarget> {
    let temporal = query.temporal.as_ref()?;
    let ResponseFunctional::InterventionResponse { outcome, interventions } = &query.functional
    else {
        return None;
    };
    let [intervention] = &**interventions else { return None };
    let units = outcome_units(cx.study, *outcome).ok()?;
    let model = ModelAssumptions::new(graph_family(cx.study), assumptions);
    let built = ObservationUnit::new(observation_unit(cx.study)).and_then(|unit| {
        let binding = WorldBinding::new(
            query.target_population.clone(),
            unit,
            OutcomeQuantity::new(*outcome, query.outcome_functional.clone(), units)?,
            Conditioning::unconditional(),
        )?;
        temporal
            .horizons
            .iter()
            .map(|&horizon| {
                let time =
                    TimeFrame::temporal(horizon, history, InitialLaw::contemporaneous_observed())?;
                let world = InterventionWorld::new(
                    ScientificWorldId::from_raw(0),
                    WorldAction::schedule(intervention.clone(), temporal.policy.clone())?,
                    false,
                    binding.clone(),
                    time,
                )?;
                Ok(ScientificTarget::new(
                    TargetForm::World(world),
                    model.clone(),
                    selection(cx.study),
                ))
            })
            .collect::<Result<Vec<_>, ScientificTargetError>>()
    });
    built.ok().and_then(horizon_targets)
}

/// Dose, outcome and hard-set levels of a mean curve or a one-dose intervention response.
fn response_grid(functional: &ResponseFunctional) -> Option<(VariableId, VariableId, Vec<f64>)> {
    match functional {
        ResponseFunctional::MeanCurve { outcome, treatment } => {
            Some((treatment.variable, *outcome, treatment.grid.values().ok()?))
        }
        ResponseFunctional::InterventionResponse { outcome, interventions } => {
            match &**interventions {
                [Intervention::Set { variable, value: Value::Float64(level) }] => {
                    Some((*variable, *outcome, vec![*level]))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

/// Resampling the study requests, over the unit its sampling design declares or,
/// without a declaration, the unit its modality implies: contiguous time blocks
/// of a series, whole units of a panel, whole environments of a multi-environment
/// study.
fn resampling_plan(study: &Study) -> Option<ResamplingPlan> {
    (study.settings.bootstrap_replicates > 0).then(|| {
        let unit = resample_unit(study);
        ResamplingPlan {
            method: if unit == ResampleUnit::CalendarBlock {
                ResamplingMethod::BlockBootstrap
            } else {
                ResamplingMethod::Bootstrap
            },
            replicates: study.settings.bootstrap_replicates,
            unit,
        }
    })
}

fn resample_unit(study: &Study) -> ResampleUnit {
    if study.declared.sampling_design.is_some() {
        return ResampleUnit::of_design(study.declared.sampling_design);
    }
    match &study.data {
        DataInput::Panel(_) => ResampleUnit::Subject,
        DataInput::MultiEnv(_) => ResampleUnit::Cluster,
        DataInput::Tabular(_) | DataInput::Temporal(_) | DataInput::Event(_) => {
            ResampleUnit::CalendarBlock
        }
    }
}

/// A declared discovery/estimation split: two contiguous windows, the gap between
/// them the embargo.
fn fold_plan(study: &Study) -> Option<FoldPlan> {
    study.declared.split.as_ref().map(|split| FoldPlan {
        folds: SPLIT_WINDOWS,
        unit: ResampleUnit::CalendarBlock,
        embargo: Some(split.gap),
    })
}

fn slot(
    role: ModelRole,
    family: &str,
    mut inputs: Vec<VariableId>,
    output: VariableId,
) -> ModelSlot {
    inputs.sort_unstable_by_key(|variable| variable.raw());
    inputs.dedup();
    ModelSlot { role, family: Arc::from(family), inputs: Arc::from(inputs), output: Some(output) }
}

/// Whether the estimator's only calibrated sampling uncertainty is its block bootstrap.
const fn bootstrap_only(estimator: Option<EstimatorId>) -> bool {
    matches!(
        estimator,
        Some(EstimatorId::TemporalLinearAdjustment | EstimatorId::TemporalSequentialGcomp)
    )
}

fn recorded_estimator(cx: &LoweringContext<'_>) -> Option<EstimatorId> {
    cx.plan.logical.record.estimator.as_deref().and_then(|name| name.parse::<EstimatorId>().ok())
}

fn estimator_family(cx: &LoweringContext<'_>) -> &'static str {
    recorded_estimator(cx).map_or(UNNAMED_ESTIMATOR, |estimator| estimator.as_str())
}

fn selection(study: &Study) -> InferenceSelection {
    match study.settings.inference {
        InferenceMode::Frequentist => InferenceSelection::Frequentist,
        InferenceMode::Bayesian(_) => InferenceSelection::Bayesian,
    }
}

fn is_class(study: &Study) -> bool {
    matches!(study.graph.class(), GraphClass::TemporalCpdag | GraphClass::TemporalPag)
}

fn graph_family(study: &Study) -> GraphFamily {
    match study.graph.class() {
        GraphClass::TemporalCpdag => GraphFamily::TemporalCpdag,
        GraphClass::TemporalPag => GraphFamily::TemporalPag,
        GraphClass::TemporalAdmg => GraphFamily::TemporalAdmg,
        _ => GraphFamily::TemporalDag,
    }
}

fn observation_unit(study: &Study) -> &'static str {
    match &study.data {
        DataInput::Panel(_) | DataInput::MultiEnv(_) => POOLED_UNIT,
        DataInput::Tabular(_) | DataInput::Temporal(_) | DataInput::Event(_) => SERIES_UNIT,
    }
}

fn schema_of(study: &Study) -> &CausalSchema {
    match &study.data {
        DataInput::Tabular(data) => data.schema(),
        DataInput::Temporal(data) | DataInput::Event(data) => data.schema(),
        DataInput::Panel(panel) => panel.schema(),
        DataInput::MultiEnv(multi) => multi.schema(),
    }
}

fn outcome_units(study: &Study, outcome: VariableId) -> Result<QuantityUnits, CausalError> {
    let units = schema_of(study).get(outcome)?.unit.as_deref().unwrap_or("unspecified");
    QuantityUnits::new(units).map_err(target_error)
}

// What each capability route this family lowers states. A capability unit's claim is composed
// from the statements of the routes that run under it.

crate::support::statement! {
    operation: crate::planner::PlanRoute::GeneralTemporalCounterfactual,
    states: "What would the same observed unit's final outcome have been under a different \
        two-step action history? Estimand: Per-unit final-outcome counterfactual and its sample \
        mean contrast for two named action histories. Graph: Fully observed two-slice Markovian \
        temporal DAG with one ordered action per slice and one final outcome; no latent \
        confounding. Scope: One fixed population and the same units in factual and counterfactual \
        worlds; histories and observation times remain aligned. For a fixed, fully observed, \
        Markovian two-slice DAG L0 -> A0 -> L1 -> A1 -> Y with additive-noise linear mechanisms V \
        = intercept + sum_p coef_p * parent_p + U_V (supplied as a fitted mechanism identity), \
        each unit's exogenous history (U_L0, U_L1, U_Y) is recovered exactly from its factual \
        trajectory (abduction), both named action histories are replayed against that same \
        history (action), and each world's final outcome is computed from it (prediction); \
        abduction, action and prediction are one function. The estimand is the per-unit outcome \
        under each history and the sample mean of their difference. Fresh noise per world would \
        answer an interventional, not a counterfactual, question. The existing static \
        edge-intervention proof does not identify a temporal or transported counterfactual. \
        Departures from the frozen wording: the mechanism class is linear additive noise with \
        closed-form abduction (the Gaussian family is never used numerically; an optional \
        per-node noise halfwidth declares a bounded noise support so an out-of-support factual \
        history is a refusing witness), not a finite SCM; the node set, horizon 2 and two worlds \
        are fixed. Abduction-action-prediction follows the structural-counterfactual procedure of \
        Pearl (2000, Causality, chapter 7); no new theorem is derived beyond its exact \
        application to an invertible additive-noise model. Digests are non-cryptographic 128-bit \
        FNV-1a fingerprints and the artifact spec_id is a blake3 hash; neither is a security \
        seal, and a coherently resealed artifact replays unless the consumer retains an \
        independent expected identity. Publishes a point only; nothing beyond the estimand and \
        scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::TemporalSelectiveExecution,
    states: "Can the fixed-population temporal counterfactual reuse its abduction when only the \
        named action histories change? Estimand: Per-unit final outcomes under two named action \
        histories and their mean contrast. Graph: Fully observed two-slice Markovian temporal \
        DAG; no latent confounding. Scope: One fixed population and snapshot; a changed snapshot, \
        graph, fit or factual value is a different abduction. The fixed two-slice additive \
        linear-Gaussian temporal theorem is unchanged; the staged executor runs the same \
        arithmetic as separate abduction and replay stages, retaining each factual history's \
        abduction under the digest of snapshot, graph, mechanism fit and factual histories. \
        Results are bit-identical to the one-shot evaluator. Publishes a point only; nothing \
        beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::CrossWorldWholePathSpread,
    states: "Whole-path spread of the checked finite-world result under declared unit sampling. \
        Estimand: Whole-path spread of the checked finite-world result under declared unit \
        sampling. Graph: The checked Rust model, query or source declaration. Scope: The retained \
        data and target coordinates specified by the checked request. Whole-path spread of the \
        checked finite-world result under declared unit sampling.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::EventCountInterval,
    states: "What inclusive count interval has measured model-conditional predictive coverage for \
        the declared scope? Estimand: Central 90% equal-tail predictive interval for one horizon \
        count. Graph: Fixed-decay linear Hawkes process. Scope: A future segment of the complete \
        observed point process. The counts whose tie-randomized rank among the recursive refit \
        predictive paths falls in the central 5% to 95% band form the declared candidate \
        interval, one seeded draw settling the boundary counts so that an exchangeable future \
        count is covered with probability 0.90 rather than at least 0.90; coverage is established \
        separately. The coverage experiment is registered and awaits independent measurement.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::SyntheticControlPoint,
    states: "What is the average post-intervention gap between one treated unit and the convex \
        combination of donors that best tracks it before the intervention? Estimand: the average \
        post-intervention treated-minus-synthetic outcome gap of the treated unit. Graph: Not \
        applicable: a graphless balanced unit-by-period panel with one treated unit. Scope: The \
        treated unit over the observed post-intervention periods; the donors are the comparison \
        pool. The donor weights minimize the pre-intervention squared gap over the simplex; the \
        reported effect is the mean post-intervention gap between the treated unit and that \
        weighted donor combination, and equals the treatment effect when the treated unit's \
        untreated path is that convex combination of the donors (a declared premise). Under a \
        declared uniform choice of the treated unit, the share of units whose statistic is at \
        least the treated unit's is an exact sharp-null tail fraction. Not inherited: no interval \
        and no standard error is published; the leave-one-donor-out placebo rank is descriptive, \
        not a p-value. Publishes a point only; nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::TemporalDependentInterval,
    states: "What sampling interval surrounds a target two-step sequence effect when observations \
        share a repeated unit? Estimand: Target mean outcome under one two-step intervention \
        sequence, with a pointwise 95% sampling interval. Graph: The fixed two-slice selection \
        ADMG and horizon-two query of the supported temporal transport cell; no longer sequence. \
        Scope: Named source and target, two ordered action times and one final outcome; complete \
        histories are grouped by repeated unit. The two-step identified functional is inherited \
        from its existing proof, not its point-only uncertainty. The implemented response \
        interval is equal-tailed whole-unit bootstrap-t using exact balanced complete-history \
        unit contributions and positive original/per-resample unit-mean standard errors through \
        the closed BalancedTemporalEstimator adapter. Whole-unit fitting and resampling preserve \
        dependence and original checked identification/factors; direct-panel and checked-source \
        artifacts remain distinct. Failed response percentile/basic methods are retired and their \
        exact measurements remain immutable archived evidence. Checked paired effects retain \
        separately measured percentile, basic and studentized constructions. No finite-sample \
        coverage theorem or arbitrary callback certificate is inherited. Exact normal scalar \
        eligibility requires its original method basis and current attesting coverage record; \
        current changed-surface attestation follows actual main-source bit-identical replay and \
        independent normal producer/consumer acceptance. Original whole-method \
        measurement5c76724f and immutable main e4 collection remain unchanged. Actual clean \
        main13705704 representative replay is bit-identical under reviewed source equivalence; \
        recovery uses one independently verified native scientific-identity projection. Current \
        attestation and final normal public/source-bound consumer gates apply. Only named scalar \
        endpoints are supported, not parameters/covariance/draws/diagnostics/simultaneous \
        intervals or arbitrary generating models. Direct response95: marginalized initial \
        state,sequence00,target law(.3,.7),complete16 binary histories/unit,n75..200,B500 \
        studentized,min_units20,maxfailedfraction.05. Original-source checked TemporalSession \
        n64..256,horizon2,exact10edges,no bidirected,selection0,lag[0,1,2,2,2],complete unique16 \
        cells/unit; response00 studentized OR paired effect11-versus00 \
        studentized/percentile/basic, each own95 record. Existing normal source proof/control \
        metadata retained; failed response/direct percentile/basic implementations retired.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::EffectConstancyTest,
    states: "Can effect constancy across a declared time partition be consumed under a checked \
        semantic contract? Estimand: effect constancy across a declared time partition. Graph: \
        Only an independently identified fixed-graph or declared structural-scenario contract; \
        this composition cell does not identify a graph. Scope: Population, regime, horizon, \
        conditioning, coordinate support and source/target snapshot identities remain separately \
        bound. Frozen acceptance boundary: Difference is 0 and Wald heterogeneity statistic is 0; \
        a 1 versus 2 case has statistic 2 under the same variance. Changed estimand, incompatible \
        partition or unknown cross-period covariance refuses the global test. This record alone \
        grants no causal or interval support. Publishes a point only; nothing beyond the estimand \
        and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::EffectConstancyBayesian,
    states: "Can the posterior mean of an effect-constancy contrast be consumed as a point? \
        Estimand: posterior mean of the constancy contrast. Graph: The declared partition. This \
        cell identifies no graph. Scope: Two periods estimating the same defined effect. Normal \
        posterior mean of the constancy contrast, using the contrast variance the frequentist \
        test already forms. A wide scale stays at the contrast. This is not a reuse of \
        recalculation.bayesian. No interval. Publishes a point only; nothing beyond the estimand \
        and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::EffectConstancyConsumers,
    states: "Can independently verified original effect-constancy evidence feed real transport \
        review, prior-source filtering/ranking and affine point-policy comparisons without \
        changing its uncertainty standing? Estimand: Diagnostic selected effect contrast, \
        data-dependent prior-source preference, and per-partition affine point-policy ranking. \
        Graph: Only an independently identified fixed-graph or declared structural-scenario \
        contract; this composition cell does not identify a graph. Scope: Population, regime, \
        horizon, conditioning, coordinate support and source/target snapshot identities remain \
        separately bound. Original effect-constancy artifact consumption verifies complete \
        retained evidence identity and recomputes its heterogeneity and covariance-aware \
        multiplicity-adjusted contrasts. The transport consumer returns only an original selected \
        oriented contrast in its original family, requiring separate transport identification. \
        The prior consumer calls the original PriorCatalog compatibility filter and rank, scoring \
        declared source partitions by negative absolute effect distance to a declared target \
        partition; this is explicitly data-dependent advisory preference, never automatic pooling \
        or posterior transfer. The policy consumer supplies each original fully supported \
        partition effect to the original affine mean decision engine using an exact declared \
        common effect coordinate, then intersects all exactly tied admissible leaders. Empty \
        intersection is retained and no optimality/generalization guarantee is issued. Original \
        calibration, point status, evidence identity and caveats are preserved. Original source \
        point_only/not_measured standing retained. Non-rejection is not proof of \
        transportability, equality or pooling; data-dependent prior preference is not valid \
        automatic transfer; policy agreement supplies no ranking confidence or generalization \
        guarantee.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::NewPeriodRefreshBayesian,
    states: "Can the posterior mean of a refreshed period response be consumed as a point? \
        Estimand: posterior mean of the refreshed period response. Graph: The existing fixed \
        two-slice graph when the window advances. Scope: The replacement period's unit outcomes. \
        Normal posterior mean of the refreshed period's outcomes, plug-in variance. A wide scale \
        stays at the refreshed response 6. This is not a reuse of recalculation.bayesian. No \
        interval. Publishes a point only; nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::TemporalUncertainInitialState,
    states: "How does uncertainty in the pre-action state change the two-step target response? \
        Estimand: Target two-step intervention mean marginalized over the uncertain initial \
        state. Graph: The existing fixed two-slice selection ADMG, with one finite observed \
        pre-action state. Scope: Target initial state precedes both actions and has its own \
        snapshot; source and target initial-state laws cannot be interchanged. The existing \
        sequence functional conditions on a specified initial-state law. This extension \
        integrates over a supplied finite target initial-state distribution: sum over s0 of \
        P_target(s0) times R(s0), where R(s0) = sum over l of P(l | s0, a1) E[y | s0, a1, l, a2] \
        is the history-conditioned response read from the complete histories (exact finite sum, \
        no new identification theorem). Plugging in a single initial state is a different \
        estimand with its own result type and label (fixed_initial_state vs \
        marginalized_initial_state); neither converts into the other. A source-labelled law or a \
        point state refuses as target evidence. Departure from the frozen wording: the law is \
        supplied with its own snapshot id and the histories supply R(s0) from the panel; the \
        existing source/target regime catalog is not re-derived here. Artifact limit: the \
        artifact re-evaluates both sums from the embedded law and a tally summary of the panel \
        (counts and outcome sums per initial state and step-2 covariate cell), not from the full \
        panel, so a coherently resealed forgery of summary, law and stored values replays; only \
        the dependent-interval artifact embeds the full panel. Digests are non-cryptographic \
        fingerprints. Publishes a point only; nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::UncertainInitialStateBayesian,
    states: "Can the posterior mean of the uncertain initial-state mixture be consumed as a \
        point? Estimand: posterior mean of the initial-state mixture. Graph: The existing fixed \
        two-slice selection diagram. Scope: A finite target initial-state law. Dirichlet \
        posterior mean of the supplied target initial-state law, then the same finite sum the \
        frequentist record evaluates. A tiny concentration stays at 0.421. This is not a reuse of \
        recalculation.bayesian. No interval. Publishes a point only; nothing beyond the estimand \
        and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::DiscoveredTemporalTransportEstimate,
    states: "Evaluate each windowed member of a checked temporal equivalence class and report an \
        agreed mean or a structural range at the declared horizon. A returned block bootstrap \
        interval is conditional on the discovered class. Estimand: Evaluate each windowed member \
        of a checked temporal equivalence class and report an agreed mean or a structural range \
        at the declared horizon. A returned block bootstrap interval is conditional on the \
        discovered class. Graph: Checked lagged DAG, temporal CPDAG or temporal PAG completion \
        envelope with a declared window. Scope: Population identities are those named in the \
        retained Rust input. Evaluate each windowed member of a checked temporal equivalence \
        class and report an agreed mean or a structural range at the declared horizon. A returned \
        block bootstrap interval is conditional on the discovered class.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::ContinuousChainTransport,
    states: "What is the paired continuous-chain contrast in the target population? Estimand: The \
        target path mean contrast and its paired percentile bootstrap interval. Graph: A \
        sequential linear DAG with randomized source treatment and independent target baselines. \
        Scope: The source and target populations given by the checked request. Fit the sequential \
        chain on randomized source rows and refit both worlds on a common stratified resampling \
        schedule. Publishes an interval; nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::SampledTemporalPathTransport,
    states: "What is the paired sampled contrast in the target population? Estimand: The paired \
        target outcome probability contrast and its Delta standard error. Graph: A time-ordered \
        finite selection ADMG and declared sampled overlap rule. Scope: The source and target \
        populations given by the checked request. The count-table plug-in evaluates the two \
        checked worlds and estimates their shared-data delta standard error. Publishes a point \
        only; nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::TemporalPathTransport,
    states: "On an explicitly time-ordered graph, what is the path-specific contrast of a \
        treatment in the target population, transported from the source evidence? Estimand: The \
        difference between the exact target outcome probabilities under the active and baseline \
        edge interventions. Graph: Explicitly time-ordered finite selection ADMG. Scope: The \
        target population of the checked transport problem; exact laws supply each cited source \
        regime. The unrolled graph is time-checked. Compare the two identified target worlds on \
        the same exact supplied factors under the declared edge intervention and baseline. Exact \
        probability contrast on the supplied finite laws.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::CrossWorldFiniteScmResume,
    states: "The cross-world execution of a finite Markovian structural model resumed under a \
        changed request. Nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::DiscoveredTemporalClassEnvelope,
    states: "The transport envelope across the members of a discovered temporal class. Nothing \
        beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::TemporalFixedPopulation,
    states: "The temporal counterfactual of a fixed population. Nothing beyond the estimand and \
        scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::Nowcast,
    states: "Given a linear-Gaussian state-space model with declared parameters, series observed \
        at their own frequencies through window aggregates of its latent series, and a ragged \
        edge, what is the joint predictive law of declared aggregate targets, optionally \
        reconciled over a declared aggregation structure? Estimand: The Gaussian predictive law \
        of the targets with its declaration and law identity, the filtered and smoothed state \
        means, the observations the model contradicts, and, when declared, the reconciled draws \
        with their lineage. Graph: Not applicable: a latent linear-Gaussian state-space model \
        on one clock. Scope: One population, regime and clock of the declared model. A value \
        that is not observed is skipped by the Kalman filter, never imputed, padded or cut \
        back, so the law is exact given the declared parameters (Durbin and Koopman, Time \
        Series Analysis by State Space Methods). A declared reconciliation \
        maps seeded joint draws of the law by the one minimum-trace projection of its declared \
        error covariance and refuses draws that do not satisfy the structure; its premise, \
        unbiased base forecasts, is the caller's. NOT inherited: any estimation of the \
        parameters, any statement about parameter uncertainty, an interval or a calibration \
        claim; a window past the clock, an unknown or repeated name, a covariance that is not \
        positive semidefinite and an incoherent structure each refuse. Publishes a law and its \
        moments; nothing beyond the estimand and scope is claimed.",
    refuses: [
        antecedent_core::reason_details::nowcast::UNKNOWN_SERIES,
        antecedent_core::reason_details::nowcast::DUPLICATE_NAME,
        antecedent_core::reason_details::nowcast::WINDOW_PAST_CLOCK,
        antecedent_core::reason_details::nowcast::VALUES_MISALIGNED,
        antecedent_core::reason_details::nowcast::PARAMETER_INVALID,
        antecedent_core::reason_details::nowcast::COVARIANCE_NOT_PSD,
        antecedent_core::reason_details::nowcast::RESOURCE_LIMIT,
        antecedent_core::reason_details::nowcast::CANCELLED,
        antecedent_core::reason_details::nowcast::ARTIFACT_INVALID,
        antecedent_core::reason_details::nowcast::ARTIFACT_REFUSED,
        antecedent_core::reason_details::nowcast::UNIT_NOT_SUPPORTED,
        antecedent_core::reason_details::reconciliation::UNKNOWN_SERIES,
        antecedent_core::reason_details::reconciliation::SERIES_MISMATCH,
        antecedent_core::reason_details::reconciliation::INCOHERENT_STRUCTURE,
        antecedent_core::reason_details::reconciliation::COVARIANCE_NOT_PSD,
        antecedent_core::reason_details::reconciliation::OPERATION_UNDECLARED,
        antecedent_core::reason_details::reconciliation::DRAWS_UNALIGNED,
    ],
}
