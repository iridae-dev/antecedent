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
            cx.study,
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
        super::query_functional(cx.study, FunctionalKind::PathSpecific, Some(query.outcome));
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
    let offered = super::plan_retained_execution_proof(cx.study, cx.plan)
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
        super::RetainedIdentification::new(None, Vec::new(), super::retention_key(cx.study))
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
    let offered = super::plan_retained_execution_proof(cx.study, cx.plan)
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
        super::RetainedIdentification::new(None, Vec::new(), super::retention_key(cx.study))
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
                cx.study,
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
            target: super::query_functional(cx.study, kind, outcome),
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
        runtime_query: super::has_runtime_callback(&study.query).then(|| study.query.clone()),
        identity_scope: if super::has_runtime_callback(&study.query) {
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
        cx.study,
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

// What each capability unit this family lowers states: its claim is composed from this
// statement (ADR 0034).

crate::support::statement! {
    operation: crate::support::units_generated::COUNTERFACTUAL_TEMPORAL_FIXED_POPULATION,
    estimand: "Per-unit final-outcome counterfactual and its sample mean contrast for two named \
        action histories.",
    applies: "One fixed population and the same units in factual and counterfactual worlds; \
        histories and observation times remain aligned.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "For a fixed, fully observed, Markovian two-slice DAG L0 -> A0 -> L1 -> A1 -> Y with \
        additive-noise linear mechanisms V = intercept + sum_p coef_p * parent_p + U_V (supplied \
        as a fitted mechanism identity), each unit's exogenous history (U_L0, U_L1, U_Y) is \
        recovered exactly from its factual trajectory (abduction), both named action histories \
        are replayed against that same history (action), and each world's final outcome is \
        computed from it (prediction); abduction, action and prediction are one function. The \
        estimand is the per-unit outcome under each history and the sample mean of their \
        difference. Fresh noise per world would answer an interventional, not a counterfactual, \
        question. The existing static edge-intervention proof does not identify a temporal or \
        transported counterfactual. Departures from the frozen wording: the mechanism class is \
        linear additive noise with closed-form abduction (the Gaussian family is never used \
        numerically; an optional per-node noise halfwidth declares a bounded noise support so an \
        out-of-support factual history is a refusing witness), not a finite SCM; the node set, \
        horizon 2 and two worlds are fixed. Abduction-action-prediction follows the \
        structural-counterfactual procedure of Pearl (2000, Causality, chapter 7); no new theorem \
        is derived beyond its exact application to an invertible additive-noise model. Digests \
        are non-cryptographic 128-bit FNV-1a fingerprints and the artifact spec_id is a blake3 \
        hash; neither is a security seal, and a coherently resealed artifact replays unless the \
        consumer retains an independent expected identity.",
    reference: "prerequisite counterfactual.path_specific_edge",
    guarantee: "shared_exogenous_history_counterfactual_linear_additive_noise_point_only",
    graph_class: "Fully observed two-slice Markovian temporal DAG with one ordered action per \
        slice and one final outcome; no latent confounding.",
    question: "What would the same observed unit's final outcome have been under a different \
        two-step action history?",
}

crate::support::statement! {
    operation: crate::support::units_generated::CROSS_WORLD_EXECUTION_TEMPORAL_SELECTIVE,
    estimand: "Per-unit final outcomes under two named action histories and their mean contrast.",
    applies: "One fixed population and snapshot; a changed snapshot, graph, fit or factual value \
        is a different abduction.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "The fixed two-slice additive linear-Gaussian temporal theorem is unchanged; the \
        staged executor runs the same arithmetic as separate abduction and replay stages, \
        retaining each factual history's abduction under the digest of snapshot, graph, mechanism \
        fit and factual histories. Results are bit-identical to the one-shot evaluator.",
    reference: "assurance/verification/provenance/cross_world_execution.temporal_selective.toml",
    guarantee: "shared_exogenous_history_counterfactual_linear_additive_noise_point_only_with_reuse",
    graph_class: "Fully observed two-slice Markovian temporal DAG; no latent confounding.",
    question: "Can the fixed-population temporal counterfactual reuse its abduction when only the \
        named action histories change?",
}

crate::support::statement! {
    operation: crate::support::units_generated::CROSS_WORLD_EXECUTION_WHOLE_PATH_SPREAD,
    estimand: "Whole-path spread of the checked finite-world result under declared unit sampling.",
    applies: "The retained data and target coordinates specified by the checked request.",
    states: "Current scientific evidence is owed for this exact Rust publisher.",
    theorem: "Whole-path spread of the checked finite-world result under declared unit sampling.",
    reference: "assurance/verification/provenance/cross_world_execution.whole_path_spread.toml",
    guarantee: "cross_world_execution_whole_path_spread",
    graph_class: "The checked Rust model, query or source declaration.",
    question: "Whole-path spread of the checked finite-world result under declared unit sampling.",
}

crate::support::statement! {
    operation: crate::support::units_generated::FORECAST_EVENT_COUNT_INTERVAL,
    estimand: "Central 90% equal-tail predictive interval for one horizon count.",
    applies: "A future segment of the complete observed point process.",
    states: "The coverage experiment is registered and awaits independent measurement.",
    theorem: "The counts whose tie-randomized rank among the recursive refit predictive paths \
        falls in the central 5% to 95% band form the declared candidate interval, one seeded draw \
        settling the boundary counts so that an exchangeable future count is covered with \
        probability 0.90 rather than at least 0.90; coverage is established separately.",
    reference: "assurance/verification/provenance/forecast.event_count_interval.toml",
    guarantee: "smoothed_rank_count_predictive_measured_scope",
    graph_class: "Fixed-decay linear Hawkes process.",
    question: "What inclusive count interval has measured model-conditional predictive coverage \
        for the declared scope?",
}

crate::support::statement! {
    operation: crate::support::units_generated::QUASI_SYNTHETIC_CONTROL,
    estimand: "the average post-intervention treated-minus-synthetic outcome gap of the treated \
        unit",
    applies: "The treated unit over the observed post-intervention periods; the donors are the \
        comparison pool.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "The donor weights minimize the pre-intervention squared gap over the simplex; the \
        reported effect is the mean post-intervention gap between the treated unit and that \
        weighted donor combination, and equals the treatment effect when the treated unit's \
        untreated path is that convex combination of the donors (a declared premise). Under a \
        declared uniform choice of the treated unit, the share of units whose statistic is at \
        least the treated unit's is an exact sharp-null tail fraction. Not inherited: no interval \
        and no standard error is published; the leave-one-donor-out placebo rank is descriptive, \
        not a p-value.",
    reference: "assurance/verification/provenance/quasi.synthetic_control.toml",
    guarantee: "point_estimate_with_descriptive_placebo_rank_and_exact_randomization_tail_no_interval",
    graph_class: "Not applicable: a graphless balanced unit-by-period panel with one treated unit.",
    question: "What is the average post-intervention gap between one treated unit and the convex \
        combination of donors that best tracks it before the intervention?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TEMPORAL_DEPENDENT_INTERVAL,
    estimand: "Target mean outcome under one two-step intervention sequence, with a pointwise 95% \
        sampling interval.",
    applies: "Named source and target, two ordered action times and one final outcome; complete \
        histories are grouped by repeated unit.",
    states: "Original whole-method measurement5c76724f and immutable main e4 collection remain \
        unchanged. Actual clean main13705704 representative replay is bit-identical under \
        reviewed source equivalence; recovery uses one independently verified native \
        scientific-identity projection. Current attestation and final normal public/source-bound \
        consumer gates apply. Historical source candidate bytes remain not_measured; only named \
        scalar endpoints are supported, not parameters/covariance/draws/diagnostics/simultaneous \
        intervals or arbitrary generating models. Direct response95: marginalized initial \
        state,sequence00,target law(.3,.7),complete16 binary histories/unit,n75..200,B500 \
        studentized,min_units20,maxfailedfraction.05. Original-source checked TemporalSession \
        n64..256,horizon2,exact10edges,no bidirected,selection0,lag[0,1,2,2,2],complete unique16 \
        cells/unit; response00 studentized OR paired effect11-versus00 \
        studentized/percentile/basic, each own95 record. Existing normal source proof/control \
        metadata retained; failed response/direct percentile/basic implementations retired.",
    theorem: "The two-step identified functional is inherited from its existing proof, not its \
        point-only uncertainty. The implemented response interval is equal-tailed whole-unit \
        bootstrap-t using exact balanced complete-history unit contributions and positive \
        original/per-resample unit-mean standard errors through the closed \
        BalancedTemporalEstimator adapter. Whole-unit fitting and resampling preserve dependence \
        and original checked identification/factors; direct-panel and checked-source artifacts \
        remain distinct. Failed response percentile/basic methods are retired and their exact \
        measurements remain immutable archived evidence. Checked paired effects retain separately \
        measured percentile, basic and studentized constructions. No finite-sample coverage \
        theorem or arbitrary callback certificate is inherited. Exact normal scalar eligibility \
        requires its original method basis and current attesting coverage record; current \
        changed-surface attestation follows actual main-source bit-identical replay and \
        independent normal producer/consumer acceptance.",
    reference: "prerequisite transport.two_step_temporal",
    guarantee: "original_native_method_replay_exact_scoped_measured_scalar_authorization",
    graph_class: "The fixed two-slice selection ADMG and horizon-two query of the supported \
        temporal transport cell; no longer sequence.",
    question: "What sampling interval surrounds a target two-step sequence effect when \
        observations share a repeated unit?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TEMPORAL_EFFECT_CONSTANCY,
    estimand: "effect constancy across a declared time partition",
    applies: "Population, regime, horizon, conditioning, coordinate support and source/target \
        snapshot identities remain separately bound.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "Frozen acceptance boundary: Difference is 0 and Wald heterogeneity statistic is 0; \
        a 1 versus 2 case has statistic 2 under the same variance. Changed estimand, incompatible \
        partition or unknown cross-period covariance refuses the global test. This record alone \
        grants no causal or interval support.",
    reference: "prerequisite feature records distribution.aligned_joint_draws, \
        distribution.meanings",
    guarantee: "global_effect_heterogeneity_test_under_frozen_null_point_only_non_rejection_never_proves_constancy",
    graph_class: "Only an independently identified fixed-graph or declared structural-scenario \
        contract; this composition cell does not identify a graph.",
    question: "Can effect constancy across a declared time partition be consumed under a checked \
        semantic contract?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TEMPORAL_EFFECT_CONSTANCY_BAYESIAN,
    estimand: "posterior mean of the constancy contrast",
    applies: "Two periods estimating the same defined effect.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "Normal posterior mean of the constancy contrast, using the contrast variance the \
        frequentist test already forms. A wide scale stays at the contrast. This is not a reuse \
        of recalculation.bayesian. No interval.",
    reference: "assurance/verification/provenance/temporal.effect_constancy.bayesian.toml",
    guarantee: "constancy_contrast_posterior_mean_point_only",
    graph_class: "The declared partition. This cell identifies no graph.",
    question: "Can the posterior mean of an effect-constancy contrast be consumed as a point?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TEMPORAL_EFFECT_CONSTANCY_CONSUMERS,
    estimand: "Diagnostic selected effect contrast, data-dependent prior-source preference, and \
        per-partition affine point-policy ranking.",
    applies: "Population, regime, horizon, conditioning, coordinate support and source/target \
        snapshot identities remain separately bound.",
    states: "Original source point_only/not_measured standing retained. Non-rejection is not \
        proof of transportability, equality or pooling; data-dependent prior preference is not \
        valid automatic transfer; policy agreement supplies no ranking confidence or \
        generalization guarantee.",
    theorem: "Original effect-constancy artifact consumption verifies complete retained evidence \
        identity and recomputes its heterogeneity and covariance-aware multiplicity-adjusted \
        contrasts. The transport consumer returns only an original selected oriented contrast in \
        its original family, requiring separate transport identification. The prior consumer \
        calls the original PriorCatalog compatibility filter and rank, scoring declared source \
        partitions by negative absolute effect distance to a declared target partition; this is \
        explicitly data-dependent advisory preference, never automatic pooling or posterior \
        transfer. The policy consumer supplies each original fully supported partition effect to \
        the original affine mean decision engine using an exact declared common scientific effect \
        coordinate, then intersects all exactly tied admissible leaders. Empty intersection is \
        retained and no optimality/generalization guarantee is issued. Original calibration, \
        point status, evidence identity and caveats are preserved.",
    reference: "assurance/verification/provenance/temporal.effect_constancy_consumers.toml; \
        assurance/verification/conformance/population_time/effect_constancy_consumers/README.md",
    guarantee: "original_constancy_evidence_real_downstream_advisory_consumers_no_inference_upgrade",
    graph_class: "Only an independently identified fixed-graph or declared structural-scenario \
        contract; this composition cell does not identify a graph.",
    question: "Can independently verified original effect-constancy evidence feed real transport \
        review, prior-source filtering/ranking and affine point-policy comparisons without \
        changing its uncertainty standing?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TEMPORAL_NEW_PERIOD_REFRESH_BAYESIAN,
    estimand: "posterior mean of the refreshed period response",
    applies: "The replacement period's unit outcomes.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "Normal posterior mean of the refreshed period's outcomes, plug-in variance. A wide \
        scale stays at the refreshed response 6. This is not a reuse of recalculation.bayesian. \
        No interval.",
    reference: "assurance/verification/provenance/temporal.new_period_refresh.bayesian.toml",
    guarantee: "refreshed_period_posterior_mean_point_only",
    graph_class: "The existing fixed two-slice graph when the window advances.",
    question: "Can the posterior mean of a refreshed period response be consumed as a point?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TEMPORAL_UNCERTAIN_INITIAL_STATE,
    estimand: "Target two-step intervention mean marginalized over the uncertain initial state.",
    applies: "Target initial state precedes both actions and has its own snapshot; source and \
        target initial-state laws cannot be interchanged.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "The existing sequence functional conditions on a specified initial-state law. This \
        extension integrates over a supplied finite target initial-state distribution: sum over \
        s0 of P_target(s0) times R(s0), where R(s0) = sum over l of P(l | s0, a1) E[y | s0, a1, \
        l, a2] is the history-conditioned response read from the complete histories (exact finite \
        sum, no new identification theorem). Plugging in a single initial state is a different \
        estimand with its own result type and label (fixed_initial_state vs \
        marginalized_initial_state); neither converts into the other. A source-labelled law or a \
        point state refuses as target evidence. Departure from the frozen wording: the law is \
        supplied with its own snapshot id and the histories supply R(s0) from the panel; the \
        existing source/target regime catalog is not re-derived here. Artifact limit: the \
        artifact re-evaluates both sums from the embedded law and a tally summary of the panel \
        (counts and outcome sums per initial state and step-2 covariate cell), not from the full \
        panel, so a coherently resealed forgery of summary, law and stored values replays; only \
        the dependent-interval artifact embeds the full panel. Digests are non-cryptographic \
        fingerprints.",
    reference: "prerequisite transport.two_step_temporal",
    guarantee: "point_marginalization_over_supplied_target_initial_state_law_exact_finite_sum",
    graph_class: "The existing fixed two-slice selection ADMG, with one finite observed \
        pre-action state.",
    question: "How does uncertainty in the pre-action state change the two-step target response?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TEMPORAL_UNCERTAIN_INITIAL_STATE_BAYESIAN,
    estimand: "posterior mean of the initial-state mixture",
    applies: "A finite target initial-state law.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "Dirichlet posterior mean of the supplied target initial-state law, then the same \
        finite sum the frequentist record evaluates. A tiny concentration stays at 0.421. This is \
        not a reuse of recalculation.bayesian. No interval.",
    reference: "assurance/verification/provenance/temporal.uncertain_initial_state.bayesian.toml",
    guarantee: "initial_state_mixture_posterior_mean_point_only",
    graph_class: "The existing fixed two-slice selection diagram.",
    question: "Can the posterior mean of the uncertain initial-state mixture be consumed as a \
        point?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_DISCOVERED_TEMPORAL_ESTIMATE,
    estimand: "Evaluate each windowed member of a checked temporal equivalence class and report \
        an agreed mean or a structural range at the declared horizon. A returned block bootstrap \
        interval is conditional on the discovered class.",
    applies: "Population identities are those named in the retained Rust input.",
    states: "Current scientific evidence is owed for this exact Rust publisher.",
    theorem: "Evaluate each windowed member of a checked temporal equivalence class and report an \
        agreed mean or a structural range at the declared horizon. A returned block bootstrap \
        interval is conditional on the discovered class.",
    reference: "assurance/verification/provenance/transport.discovered_temporal_estimate.toml",
    guarantee: "transport_discovered_temporal_estimate",
    graph_class: "Checked lagged DAG, temporal CPDAG or temporal PAG completion envelope with a \
        declared window.",
    question: "Evaluate each windowed member of a checked temporal equivalence class and report \
        an agreed mean or a structural range at the declared horizon. A returned block bootstrap \
        interval is conditional on the discovered class.",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_TEMPORAL_PATH_CONTINUOUS,
    estimand: "The target path mean contrast and its paired percentile bootstrap interval.",
    applies: "The source and target populations given by the checked request.",
    states: "Inference claim interval; nothing beyond the estimand and scope is claimed.",
    theorem: "Fit the sequential chain on randomized source rows and refit both worlds on a \
        common stratified resampling schedule.",
    reference: "assurance/verification/provenance/transport.temporal_path_specific.toml",
    guarantee: "compiler_bound_paired_target_contrast",
    graph_class: "A sequential linear DAG with randomized source treatment and independent target \
        baselines.",
    question: "What is the paired continuous-chain contrast in the target population?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_TEMPORAL_PATH_SAMPLED,
    estimand: "The paired target outcome probability contrast and its Delta standard error.",
    applies: "The source and target populations given by the checked request.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "The count-table plug-in evaluates the two checked worlds and estimates their \
        shared-data delta standard error.",
    reference: "assurance/verification/provenance/transport.temporal_path_specific.toml",
    guarantee: "compiler_bound_paired_target_contrast",
    graph_class: "A time-ordered finite selection ADMG and declared sampled overlap rule.",
    question: "What is the paired sampled contrast in the target population?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_TEMPORAL_PATH_SPECIFIC,
    estimand: "The difference between the exact target outcome probabilities under the active and \
        baseline edge interventions.",
    applies: "The target population of the checked transport problem; exact laws supply each \
        cited source regime.",
    states: "Exact probability contrast on the supplied finite laws.",
    theorem: "The unrolled graph is time-checked. Compare the two identified target worlds on the \
        same exact supplied factors under the declared edge intervention and baseline.",
    reference: "assurance/verification/provenance/transport.temporal_path_specific.toml",
    guarantee: "exact_contrast_on_supplied_finite_laws_and_independent_replay",
    graph_class: "Explicitly time-ordered finite selection ADMG.",
    question: "On an explicitly time-ordered graph, what is the path-specific contrast of a \
        treatment in the target population, transported from the source evidence?",
}

// What each route cell this module lowers states, on the coordinates it holds on (ADR 0034).

crate::support::statement! {
    operation: super::RouteCell::TemporalCrossWorldClass,
    states: "The sampling weights of a resampled series are read by the slope fits. A mapped \
        coefficient prior and a nonempty back-door set refuse. Linear point on each identified \
        completion whose back-door set is empty, using the existing temporal linear adjustment \
        slopes. The published point is the completion-weighted mean; enumeration is not a \
        posterior probability. Nested is the direct slope times the treatment contrast. \
        Path-specific is the one-mediator edge product. Counterfactual is the total slope times \
        the contrast. InterventionalDistribution publishes the linear interventional mean. The \
        Bayesian point is the completion-weighted mean of isotropic posterior means. A nonempty \
        back-door set and a mapped coefficient prior are refused.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalCrossWorldClass,
    when: [crate::support::SupportInference::Bayesian],
    states: "Interval: each identified completion's functional is drawn from the tempered \
        Gaussian-likelihood slope posterior of its regressions; one completion publishes that \
        posterior and its equal-tailed credible interval, several publish an interval for the \
        identified set over the completion posteriors (enumeration weights are not posterior \
        mass, so the completion posteriors are not mixed).",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalCrossWorldClass,
    when: [crate::support::SupportInference::Frequentist],
    states: "Interval: one shared circular-block bootstrap of series times refits every \
        regression of every identified completion on the same resampled times and reapplies the \
        frozen completion weights (CircularBlockSe for the reported completion-weighted point); \
        with several completions an Imbens-Manski interval for the identified set over the \
        completions is read off the same replicates. Withheld when no replicates are requested, \
        the bootstrap is cancelled, or too few replicates survive.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalCrossWorldClass,
    when: [crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportStructure::Accepted],
    states: "Linear unfolded point of a temporal cross-world effect on a TemporalCpdag accepted \
        with one lag: the nested direct effect, the path-specific effect through the mediator, \
        the total effect of a counterfactual and the interventional-mean contrast, read from the \
        temporal linear adjustment slopes under the back-door set of the declared graph; a class \
        graph runs on every completion and publishes the completion-weighted mean.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalCrossWorldClass,
    when: [crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportStructure::Explicit],
    states: "Linear unfolded point of a temporal cross-world effect on a TemporalCpdag supplied \
        with one lag: the nested direct effect, the path-specific effect through the mediator, \
        the total effect of a counterfactual and the interventional-mean contrast, read from the \
        temporal linear adjustment slopes under the back-door set of the declared graph; a class \
        graph runs on every completion and publishes the completion-weighted mean.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalCrossWorldClass,
    when: [crate::support::SupportGraphClass::TemporalPag, crate::support::SupportStructure::Accepted],
    states: "Linear unfolded point of a temporal cross-world effect on a TemporalPag accepted \
        with one lag: the nested direct effect, the path-specific effect through the mediator, \
        the total effect of a counterfactual and the interventional-mean contrast, read from the \
        temporal linear adjustment slopes under the back-door set of the declared graph; a class \
        graph runs on every completion and publishes the completion-weighted mean.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalCrossWorldClass,
    when: [crate::support::SupportGraphClass::TemporalPag, crate::support::SupportStructure::Explicit],
    states: "Linear unfolded point of a temporal cross-world effect on a TemporalPag supplied \
        with one lag: the nested direct effect, the path-specific effect through the mediator, \
        the total effect of a counterfactual and the interventional-mean contrast, read from the \
        temporal linear adjustment slopes under the back-door set of the declared graph; a class \
        graph runs on every completion and publishes the completion-weighted mean.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalCrossWorldClass,
    when: [crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Bayesian],
    states: "TemporalCpdag, accepted, Bayesian.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalCrossWorldClass,
    when: [crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportStructure::Explicit, crate::support::SupportInference::Bayesian],
    states: "TemporalCpdag, explicit, Bayesian.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalCrossWorldClass,
    when: [crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Frequentist],
    states: "TemporalCpdag, accepted, Frequentist.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalCrossWorldClass,
    when: [crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportStructure::Explicit, crate::support::SupportInference::Frequentist],
    states: "TemporalCpdag, explicit, Frequentist.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalCrossWorldClass,
    when: [crate::support::SupportGraphClass::TemporalPag, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Bayesian],
    states: "TemporalPag, accepted, Bayesian.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalCrossWorldClass,
    when: [crate::support::SupportGraphClass::TemporalPag, crate::support::SupportStructure::Explicit, crate::support::SupportInference::Bayesian],
    states: "TemporalPag, explicit, Bayesian.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalCrossWorldClass,
    when: [crate::support::SupportGraphClass::TemporalPag, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Frequentist],
    states: "TemporalPag, accepted, Frequentist.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalCrossWorldClass,
    when: [crate::support::SupportGraphClass::TemporalPag, crate::support::SupportStructure::Explicit, crate::support::SupportInference::Frequentist],
    states: "TemporalPag, explicit, Frequentist.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalCrossWorldDag,
    states: "The sampling weights of a resampled series are read by the slope fits. A mapped \
        coefficient prior and a nonempty back-door set refuse. A mapped coefficient prior is \
        refused.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalCrossWorldDag,
    when: [crate::support::SupportInference::Frequentist],
    states: "Interval: one shared circular-block bootstrap of series times (the dependent-series \
        design; each design row keeps its lag window from the original series) refits every \
        regression the point reads on each replicate, nuisance and adjustment coefficients and \
        any modifier mean included; the replicate SD carries the circular fixed-b and Bartlett \
        kernel-bias factors (CircularBlockSe at the reported level). No interval is published \
        when no replicates are requested, the bootstrap is cancelled, or too few replicates \
        survive.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalCrossWorldDag,
    when: [crate::support::SupportQuery::InterventionalDistribution],
    states: "Linear unfolded point on an explicit or accepted TemporalDag, one lag, empty \
        back-door set. Nested is the direct slope times the treatment contrast. Path-specific is \
        the one-mediator edge product. Counterfactual is the total slope times the contrast. \
        InterventionalDistribution publishes the linear interventional mean, not a discrete atom \
        table.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalCrossWorldDag,
    when: [crate::support::SupportQuery::NestedCounterfactualEffect],
    states: "Linear unfolded point on an explicit or accepted TemporalDag, one lag, empty \
        back-door set. Nested is the direct slope times the treatment contrast. Path-specific is \
        the one-mediator edge product. Counterfactual is the total slope times the contrast. \
        InterventionalDistribution publishes the linear interventional mean, not a discrete atom \
        table.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalCrossWorldDag,
    when: [crate::support::SupportQuery::PathSpecificEffect],
    states: "Linear unfolded point on an explicit or accepted TemporalDag, one lag, empty \
        back-door set. Nested is the direct slope times the treatment contrast. Path-specific is \
        the one-mediator edge product. Counterfactual is the total slope times the contrast. \
        InterventionalDistribution publishes the linear interventional mean, not a discrete atom \
        table.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalCrossWorldDag,
    when: [crate::support::SupportStructure::Accepted],
    states: "Linear unfolded point of a temporal cross-world effect on a TemporalDag accepted \
        with one lag: the nested direct effect, the path-specific effect through the mediator, \
        the total effect of a counterfactual and the interventional-mean contrast, read from the \
        temporal linear adjustment slopes under the back-door set of the declared graph.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalCrossWorldDag,
    when: [crate::support::SupportStructure::Explicit],
    states: "Linear unfolded point of a temporal cross-world effect on a TemporalDag supplied \
        with one lag: the nested direct effect, the path-specific effect through the mediator, \
        the total effect of a counterfactual and the interventional-mean contrast, read from the \
        temporal linear adjustment slopes under the back-door set of the declared graph.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalCrossWorldDag,
    when: [crate::support::SupportQuery::Counterfactual, crate::support::SupportInference::Bayesian],
    states: "Bayesian unit counterfactual on an explicit or accepted TemporalDag, one lag, empty \
        back-door set: the posterior of the total slope (estimator bayesian.temporal.gcomp) times \
        the treatment contrast, published with an equal-tailed credible interval and its \
        posterior draws.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalCrossWorldDag,
    when: [crate::support::SupportQuery::InterventionalDistribution, crate::support::SupportQuery::NestedCounterfactualEffect, crate::support::SupportQuery::PathSpecificEffect, crate::support::SupportInference::Bayesian],
    states: "Interval: equal-tailed credible interval from joint draws of every regression's \
        Gaussian-likelihood posterior under the isotropic slope prior (residual variance plugged \
        in; covariance widened by the aligned rows over the effective rows of the slope scores); \
        draw d of every regression enters draw d of the functional, and the published point is \
        the functional at the posterior-mean coefficients.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalCrossWorldDag,
    when: [crate::support::SupportQuery::Counterfactual, crate::support::SupportInference::Frequentist],
    states: "Linear unfolded point on an explicit or accepted TemporalDag, one lag, empty \
        back-door set. Nested is the direct slope times the treatment contrast. Path-specific is \
        the one-mediator edge product. Counterfactual is the total slope times the contrast. \
        InterventionalDistribution publishes the linear interventional mean, not a discrete atom \
        table.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectAdmg,
    states: "The window holds three periods (the history, the treated period and the outcome \
        period) and is identified by the complete ID algorithm (IDC for a conditional contrast). \
        A window that holds a hedge is refused with the next attempts, and a modifier a treated \
        period can reach is refused. Contemporaneous atoms and multiple outcome horizons are \
        refused.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectAdmg,
    when: [crate::support::SupportInference::Frequentist],
    states: "Frequentist: the identified functional is evaluated by the finite-discrete plug-in \
        on the lag-aligned window table, with circular blocks of consecutive windows (never \
        shorter than the window) for uncertainty when replicates are requested.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectAdmg,
    when: [crate::support::SupportQuery::PulseEffect],
    states: "Contrast of a pulse of the treatment at the first treated period read at the next \
        period, on a supplied or accepted TemporalAdmg, unconditional on any variable but the \
        modifier, finite-discrete series.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectAdmg,
    when: [crate::support::SupportQuery::SustainedEffect],
    states: "Contrast of the treatment held at the first treated period and the one after it, \
        read at the second, on a supplied or accepted TemporalAdmg, unconditional on any variable \
        but the modifier, finite-discrete series.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectAdmg,
    when: [crate::support::SupportQuery::TemporalConditionalPulse],
    states: "Contrast of a pulse of the treatment contrasted within the levels of a modifier read \
        at the first treated period and averaged over the modifier, on a supplied or accepted \
        TemporalAdmg, unconditional on any variable but the modifier, finite-discrete series.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectAdmg,
    when: [crate::support::SupportQuery::TemporalConditionalSustained],
    states: "Contrast of the held treatment contrasted within the levels of a modifier read at \
        the first treated period and averaged over the modifier, on a supplied or accepted \
        TemporalAdmg, unconditional on any variable but the modifier, finite-discrete series.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectAdmg,
    when: [crate::support::SupportValidation::Cheap],
    states: "Validation cheap: Cheap validation refits the plug-in on a random contiguous stretch \
        of 80% of the windows and on windows whose treatment columns are rotated together by \
        whole windows; full adds a 50% stretch and a split-half stationarity test.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectAdmg,
    when: [crate::support::SupportValidation::Full],
    states: "Validation full: Cheap validation refits the plug-in on a random contiguous stretch \
        of 80% of the windows and on windows whose treatment columns are rotated together by \
        whole windows; full adds a 50% stretch and a split-half stationarity test.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::AverageEffect],
    states: "An AverageEffect on one series under a temporal graph denotes the lag-0 contrast \
        E[Y_t | do(X_t = active)] - E[Y_t | do(X_t = control)]. A class graph posterior under \
        Bayesian inference mixes the frequentist-style suite (no predictive checks, no prior \
        sensitivity). The e-value passes only through the confidence limit of the effect, so a \
        TemporalDag Frequentist study without bootstrap replicates (no standard error) reports it \
        uninformative and failed, correctly, while the class and graph-posterior studies pass it. \
        Effect modifiers, a non-mean functional and a population other than AllObserved are \
        refused (next attempt: TemporalConditionalPulse or a temporal ResponseCurve).",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::TemporalConditionalPulse, crate::support::SupportQuery::TemporalConditionalSustained],
    states: "The circular-block bootstrap stability of a conditional effect is refused, not run: \
        the interaction design reads no sampling weights, and a weighted series is refused by the \
        class path as it is by the TemporalDag path. One-modifier marginal effect on each \
        identified completion of the temporal class, using the existing temporal linear \
        adjustment fit. The published point is the completion-weighted mean; enumeration is not a \
        posterior probability. W is contemporaneous with the outcome. A single step only. The \
        Bayesian point is the completion-weighted mean of isotropic posterior means. More than \
        one modifier, a multi-step window and a mapped coefficient prior are refused.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportInference::Bayesian],
    states: "Per identified TemporalDag/MAG completion: bayesian_temporal_gcomp. With ClassPrior, \
        aggregate_effect_envelope mixes draws and retains unidentified mass. Runtime class stays \
        incomplete. cheap/full run envelope refuters/PPC on the mixed contrast.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportQuery::SustainedEffect, crate::support::SupportInference::Bayesian],
    states: "Every completion or graph atom is fitted under this correction before mixing. The \
        prior PPC simulates from the prior in force.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::SustainedEffect, crate::support::SupportInference::Bayesian],
    states: "Single-step shares the Bayesian Pulse combiner. Multi-step uses sequential g-comp on \
        directed completions; bidirected MAG completions are unevaluable (mass retained).",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::TemporalConditionalPulse, crate::support::SupportQuery::TemporalConditionalSustained, crate::support::SupportInference::Bayesian],
    states: "Interval: each identified completion's functional is drawn from the tempered \
        Gaussian-likelihood slope posterior of its regressions; one completion publishes that \
        posterior and its equal-tailed credible interval, several publish an interval for the \
        identified set over the completion posteriors (enumeration weights are not posterior \
        mass, so the completion posteriors are not mixed).",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportInference::Frequentist],
    states: "Completing the graph yourself is still the TemporalDag coordinate.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportQuery::SustainedEffect, crate::support::SupportInference::Frequentist],
    states: "Requested replicates share one circular-block resample across completions with \
        frozen weights; unidentified mass is not mixed into the SE. \
        estimate.envelope.se_omits_between_atom_variance is emitted only when that SE is \
        non-finite. Frequentist uncertainty (when replicates are requested) is a shared \
        circular-block bootstrap over lag-aligned series times: blocks of consecutive times are \
        resampled over the window where every completion's maximal lag window is available, each \
        completion's lag-aligned design keeps its rows' original lag windows (no row pairs an \
        outcome with lags from an unrelated block), every contributing completion is refit on the \
        same resampled times, and the replicate SD is scaled by the circular-Bartlett fixed-b \
        factor. Block length is max(span, ⌈m^{1/3}⌉) over the m shared times (span = the unfolded \
        history + horizon window), lengthened to ⌈b_PW·m^{1/6}⌉ (the Politis-White length at the \
        fixed-b testing rate) when any completion's influence, the mixture score, or any fitted \
        regression's normal-equation score (residuals included) is persistently dependent; \
        estimate.temporal.circular_block_se.short_series warns when the score effective rows (the \
        smallest over every atom's and the mixture's score of the lag-1 and block-length \
        readings) fall below 155 (docs/short-series-thresholds.md). The scalar identified set \
        carries identified_set_interval, an Imbens-Manski interval with per-completion endpoints \
        from the same replicates that covers the true effect with asymptotic probability at least \
        90% whenever it is one retained identified completion's effect (conservative while \
        completions nearly agree relative to their SDs; flagged truncated, with a warning, when \
        the completion enumeration or its equivalence audit is capped).",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::SustainedEffect, crate::support::SupportInference::Frequentist],
    states: "Multi-step Sustained identifies each completion, then sequential g-comp on directed \
        members; bidirected MAG completions stay unevaluable.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::TemporalConditionalPulse, crate::support::SupportQuery::TemporalConditionalSustained, crate::support::SupportInference::Frequentist],
    states: "Interval: one shared circular-block bootstrap of series times refits every \
        regression of every identified completion on the same resampled times and reapplies the \
        frozen completion weights (CircularBlockSe for the reported completion-weighted point); \
        with several completions an Imbens-Manski interval for the identified set over the \
        completions is read off the same replicates. Withheld when no replicates are requested, \
        the bootstrap is cancelled, or too few replicates survive.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::TemporalConditionalPulse, crate::support::SupportQuery::TemporalConditionalSustained, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "The functional refuter state runs the circular-shift placebo treatment, \
        contiguous-window subset stability and, under full, the placebo outcome and the \
        negative-control outcome, pre-trend and anticipation checks (Bayesian: placebo treatment, \
        prior sensitivity and, under full, the placebo outcome, the posterior predictive check of \
        a lag-aware reference model and the same control checks); the placebo and control checks \
        sit at the exact null 0 and the stability checks at the original value, and a planted \
        effect of the treatment of the pulse period is detected by the pre-trend check.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportInference::Bayesian],
    states: "With ClassPrior, aggregate_effect_envelope mixes draws and retains unidentified \
        mass; the blended mean is identified-mass-only under default EnvelopeOptions.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportInference::Frequentist],
    states: "Completions are TemporalDag MEC members; each is identified with \
        temporal.backdoor.unfolded and estimated with temporal.linear.adjustment, then \
        mass-weighted.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::SustainedEffect, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportInference::Frequentist],
    states: "Single-step Sustained shares the TemporalCpdag Pulse envelope.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportInference::Frequentist],
    states: "Circle marks refine to directed or bidirected MAG members; each is identified with \
        temporal MAG adjustment after a visibility check, then mass-weighted. Finite-window \
        equivalence is audited; a capped audit cannot confer class-wide point identification. \
        Tail-tail selection edges refuse.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::SustainedEffect, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportInference::Frequentist],
    states: "Single-step Sustained shares the TemporalPag Pulse envelope.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Full],
    states: "Full prior sensitivity perturbs the prior in force (variance-multiplier grid around \
        a staged or transferred prior, alpha grid for a prior-bank compose, isotropic scale grid \
        only when no prior was supplied); the prior PPC simulates from that prior and the \
        posterior PPC adds a lag-1 residual-autocorrelation (serial) discrepancy.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportQuery::SustainedEffect, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Bayesian],
    states: "Accepted structure shares the explicit combiner.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::SustainedEffect, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Full],
    states: "Full prior sensitivity perturbs the prior in force (variance-multiplier grid around \
        a staged or transferred prior, alpha grid for a prior-bank compose, isotropic scale grid \
        only when no prior was supplied, which is always the case for multi-step windows because \
        they refuse transfer); the prior PPC simulates from that prior and the posterior PPC adds \
        a lag-1 residual-autocorrelation (serial) discrepancy.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Full],
    states: "Full suite runs on each completion against its own pulse, mixed by completion mass.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::SustainedEffect, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Full],
    states: "Full suite on each completion against its own single-step Sustained effect, mixed by \
        completion mass.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportStructure::Explicit, crate::support::SupportInference::Bayesian],
    states: "Transfer binds lag-aware coefficient names (coef_<var>@lag<k>): identical-subspace \
        or effect-functional transfer across a different lag, window, or covariate layout, or \
        from an artifact without lag-aware names, fails closed unless an explicit NamedParameters \
        mapping is declared.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::None],
    states: "A capped completion search cannot confer class-wide identification (full_mass_scope, \
        truncated_atoms) and cannot publish a full-class mixture.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::TemporalConditionalPulse, crate::support::SupportQuery::TemporalConditionalSustained, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Bayesian],
    states: "TemporalCpdag, accepted, Bayesian.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::TemporalConditionalPulse, crate::support::SupportQuery::TemporalConditionalSustained, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportStructure::Explicit, crate::support::SupportInference::Bayesian],
    states: "TemporalCpdag, explicit, Bayesian.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Frequentist],
    states: "Accepted TemporalCpdag uses the same mass-weighted temporal-backdoor envelope as \
        explicit.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Cheap],
    states: "Cheap suite runs on each completion against its own pulse, mixed by completion mass; \
        OverlapRefuter is NotApplicable on a temporal-unfolded design.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::SustainedEffect, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Frequentist],
    states: "Accepted TemporalCpdag single-step Sustained shares the explicit Pulse envelope.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::SustainedEffect, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Cheap],
    states: "Cheap suite on each completion against its own Sustained effect, mixed by completion \
        mass, including multi-step sequential refits per directed completion.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::TemporalConditionalPulse, crate::support::SupportQuery::TemporalConditionalSustained, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Frequentist],
    states: "TemporalCpdag, accepted, Frequentist.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::TemporalConditionalPulse, crate::support::SupportQuery::TemporalConditionalSustained, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportStructure::Explicit, crate::support::SupportInference::Frequentist],
    states: "TemporalCpdag, explicit, Frequentist.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::TemporalConditionalPulse, crate::support::SupportQuery::TemporalConditionalSustained, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Bayesian],
    states: "TemporalPag, accepted, Bayesian.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::TemporalConditionalPulse, crate::support::SupportQuery::TemporalConditionalSustained, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportStructure::Explicit, crate::support::SupportInference::Bayesian],
    states: "TemporalPag, explicit, Bayesian.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Frequentist],
    states: "Accepted TemporalPag uses the same mass-weighted completion envelope as explicit.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Cheap],
    states: "Cheap suite runs on each completion against its own pulse, mixed by completion mass.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::SustainedEffect, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Frequentist],
    states: "Accepted TemporalPag single-step Sustained shares the explicit Pulse envelope.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::SustainedEffect, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Cheap],
    states: "Cheap suite on each completion against its own single-step Sustained effect, mixed \
        by completion mass.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::TemporalConditionalPulse, crate::support::SupportQuery::TemporalConditionalSustained, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Frequentist],
    states: "TemporalPag, accepted, Frequentist.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::TemporalConditionalPulse, crate::support::SupportQuery::TemporalConditionalSustained, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportStructure::Explicit, crate::support::SupportInference::Frequentist],
    states: "TemporalPag, explicit, Frequentist.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Cheap],
    states: "Accepted TemporalCpdag cheap suite shares the explicit envelope estimator.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Full],
    states: "Accepted TemporalCpdag full suite shares the explicit envelope estimator.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportStructure::Explicit, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::None],
    states: "Incomplete TemporalCpdag stays TemporalCpdag, including a fully oriented supplied \
        graph.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::SustainedEffect, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Cheap],
    states: "Accepted TemporalCpdag cheap single-step Sustained shares the explicit envelope.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::SustainedEffect, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Full],
    states: "Accepted TemporalCpdag full single-step Sustained shares the explicit envelope.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Cheap],
    states: "Accepted TemporalPag cheap suite shares the explicit envelope estimator.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Full],
    states: "Accepted TemporalPag full suite shares the explicit envelope estimator.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportStructure::Explicit, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::None],
    states: "Incomplete TemporalPag stays TemporalPag, including a fully oriented supplied graph.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::SustainedEffect, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Cheap],
    states: "Accepted TemporalPag cheap single-step Sustained shares the explicit envelope.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectClass,
    when: [crate::support::SupportQuery::SustainedEffect, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Full],
    states: "Accepted TemporalPag full single-step Sustained shares the explicit envelope.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectDag,
    when: [crate::support::SupportQuery::AverageEffect],
    states: "An AverageEffect on one series under a temporal graph denotes the lag-0 contrast \
        E[Y_t | do(X_t = active)] - E[Y_t | do(X_t = control)]. A class graph posterior under \
        Bayesian inference mixes the frequentist-style suite (no predictive checks, no prior \
        sensitivity). The e-value passes only through the confidence limit of the effect, so a \
        TemporalDag Frequentist study without bootstrap replicates (no standard error) reports it \
        uninformative and failed, correctly, while the class and graph-posterior studies pass it. \
        Effect modifiers, a non-mean functional and a population other than AllObserved are \
        refused (next attempt: TemporalConditionalPulse or a temporal ResponseCurve).",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectDag,
    when: [crate::support::SupportQuery::PulseEffect],
    states: "When unfolding cannot certify because an ancestor of the treatment lies on a lagged \
        cycle (for example an autoregressive treatment edge t[t-1] -> t[t], as PCMCI commonly \
        discovers), the single-step pulse is identified by parent adjustment: Z = pa(T[t]), its \
        lagged and contemporaneous parents, derivation rule temporal.parent_adjustment. Its \
        premises are recorded as identification assumptions and enter the identification-product \
        identity: causal sufficiency (the accepted TemporalDag carries no latent or bidirected \
        structure) and every parent an oriented edge observed at its lag; a parent beyond \
        max_history_lag refuses. The fit is the same estimator on the declared set. Multi-step \
        Sustained, TemporalCpdag/TemporalPag completions and graph-posterior atoms are identified \
        by unfolding alone.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectDag,
    when: [crate::support::SupportQuery::SustainedEffect],
    states: "Multi-step windows additionally use temporal.sequential.gcomp: every treatment \
        offset is intervened on, on an identified unfolded linear-additive Dag, AllObserved \
        complete rows, no split.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectDag,
    when: [crate::support::SupportQuery::TemporalConditionalPulse, crate::support::SupportQuery::TemporalConditionalSustained],
    states: "The circular-block bootstrap stability of a conditional effect is refused, not run: \
        the interaction design reads no sampling weights, and a weighted series is refused by the \
        class path as it is by the TemporalDag path.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectDag,
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportInference::Bayesian],
    states: "Not a matrix axis.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectDag,
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportQuery::SustainedEffect, crate::support::SupportInference::Bayesian],
    states: "The prior PPC simulates from the prior in force.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectDag,
    when: [crate::support::SupportQuery::SustainedEffect, crate::support::SupportInference::Bayesian],
    states: "Transfer binds lag-aware coefficient names (coef_<var>@lag<k>): identical-subspace \
        or effect-functional transfer across a different lag, window, or covariate layout, or \
        from an artifact without lag-aware names, fails closed unless an explicit NamedParameters \
        mapping is declared. Bayesian conjugate/Laplace fit each stationary Gaussian mechanism \
        once on its complete observed rows and reuse its coefficient draws across time copies. \
        HMC composition requires derived-contrast diagnostics and is refused. Multi-step windows \
        keep isotropic per-mechanism priors.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectDag,
    when: [crate::support::SupportQuery::TemporalConditionalPulse, crate::support::SupportInference::Bayesian],
    states: "Same marginal pulse as the Frequentist cell. A mapped coefficient prior is refused.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectDag,
    when: [crate::support::SupportQuery::TemporalConditionalPulse, crate::support::SupportQuery::TemporalConditionalSustained, crate::support::SupportInference::Bayesian],
    states: "Interval: equal-tailed credible interval from joint draws of every regression's \
        Gaussian-likelihood posterior under the isotropic slope prior (residual variance plugged \
        in; covariance widened by the aligned rows over the effective rows of the slope scores); \
        draw d of every regression enters draw d of the functional, and the published point is \
        the functional at the posterior-mean coefficients.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectDag,
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportInference::Frequentist],
    states: "Dispatches through execute_temporal to TemporalLinearAdjustment directly, not by \
        slicing a ResponseCurve surface; agrees numerically with surface[active]-surface[control] \
        at the pulse lag and horizon on temporal_dose_horizon via shared adjustment machinery.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectDag,
    when: [crate::support::SupportQuery::SustainedEffect, crate::support::SupportInference::Frequentist],
    states: "Multi-step Frequentist uncertainty resamples circular blocks of consecutive \
        lag-aligned rows shared across mechanisms (block at least max(max lag + 1, ⌈n^{1/3}⌉) \
        rows, lengthened to ⌈b_PW·n^{1/6}⌉, at most n/3, when the contrast influence or any \
        mechanism's normal-equation score (residuals included) is persistently dependent), and \
        the replicate SD is scaled by the circular-Bartlett fixed-b factor.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectDag,
    when: [crate::support::SupportQuery::TemporalConditionalPulse, crate::support::SupportInference::Frequentist],
    states: "W is contemporaneous with the outcome. A single step only. More than one modifier, a \
        multi-step window and a mapped coefficient prior are refused.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectDag,
    when: [crate::support::SupportQuery::TemporalConditionalPulse, crate::support::SupportQuery::TemporalConditionalSustained, crate::support::SupportInference::Frequentist],
    states: "Interval: one shared circular-block bootstrap of series times (the dependent-series \
        design; each design row keeps its lag window from the original series) refits every \
        regression the point reads on each replicate, nuisance and adjustment coefficients and \
        any modifier mean included; the replicate SD carries the circular fixed-b and Bartlett \
        kernel-bias factors (CircularBlockSe at the reported level). No interval is published \
        when no replicates are requested, the bootstrap is cancelled, or too few replicates \
        survive.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectDag,
    when: [crate::support::SupportQuery::TemporalConditionalSustained, crate::support::SupportInference::Frequentist],
    states: "Same functional as the conditional pulse. Multi-step windows are refused.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectDag,
    when: [crate::support::SupportQuery::SustainedEffect, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "Multi-step cheap/full refit the actual sequential model; single-regression \
        sensitivity formulas are explicitly inapplicable, with sequential unobserved-confounder \
        perturbations available.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectDag,
    when: [crate::support::SupportQuery::TemporalConditionalPulse, crate::support::SupportQuery::TemporalConditionalSustained, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "The functional refuter state runs the circular-shift placebo treatment, \
        contiguous-window subset stability and, under full, the placebo outcome and the \
        negative-control outcome, pre-trend and anticipation checks (Bayesian: placebo treatment, \
        prior sensitivity and, under full, the placebo outcome, the posterior predictive check of \
        a lag-aware reference model and the same control checks); the placebo and control checks \
        sit at the exact null 0 and the stability checks at the original value, and a planted \
        effect of the treatment of the pulse period is detected by the pre-trend check.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectDag,
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportStructure::Explicit, crate::support::SupportInference::Bayesian],
    states: "Transfer binds lag-aware coefficient names (coef_<var>@lag<k>): identical-subspace \
        or effect-functional transfer across a different lag, window, or covariate layout, or \
        from an artifact without lag-aware names, fails closed unless an explicit NamedParameters \
        mapping is declared.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectDag,
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Full],
    states: "Full prior sensitivity perturbs the prior in force (variance-multiplier grid around \
        a staged or transferred prior, alpha grid for a prior-bank compose, isotropic scale grid \
        only when no prior was supplied); the prior PPC simulates from that prior and the \
        posterior PPC adds a lag-1 residual-autocorrelation (serial) discrepancy.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectDag,
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportQuery::SustainedEffect, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Cheap],
    states: "Cheap suite runs only sensitivity.evalue (plus PPC: execute_bayesian runs PPC under \
        any non-None refute suite); OverlapRefuter is NotApplicable on a temporal-unfolded design \
        (per-run skip surfaced as a refute.validator.not_applicable diagnostic, not the support \
        matrix's not_applicable).",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectDag,
    when: [crate::support::SupportQuery::SustainedEffect, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "Bayesian PPC checks each stationary mechanism separately; full prior sensitivity \
        refits the composed effect.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectDag,
    when: [crate::support::SupportQuery::SustainedEffect, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Full],
    states: "Full prior sensitivity perturbs the prior in force (variance-multiplier grid around \
        a staged or transferred prior, alpha grid for a prior-bank compose, isotropic scale grid \
        only when no prior was supplied, which is always the case for multi-step windows because \
        they refuse transfer); the prior PPC simulates from that prior and the posterior PPC adds \
        a lag-1 residual-autocorrelation (serial) discrepancy.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectDag,
    when: [crate::support::SupportQuery::TemporalConditionalPulse, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Bayesian],
    states: "Same Bayesian posterior-mean pulse as the explicit cell, on an accepted TemporalDag.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectDag,
    when: [crate::support::SupportQuery::TemporalConditionalPulse, crate::support::SupportStructure::Explicit, crate::support::SupportInference::Bayesian],
    states: "The published number is the posterior mean of that functional under an isotropic \
        Gaussian prior on the slope coefficients, with the least-squares residual variance \
        plugged in.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectDag,
    when: [crate::support::SupportQuery::TemporalConditionalSustained, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Bayesian],
    states: "Same Bayesian single-step conditional sustained effect as the explicit cell, on an \
        accepted TemporalDag.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectDag,
    when: [crate::support::SupportQuery::TemporalConditionalSustained, crate::support::SupportStructure::Explicit, crate::support::SupportInference::Bayesian],
    states: "Posterior mean of the single-step conditional sustained effect under the isotropic \
        slope prior.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectDag,
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportQuery::SustainedEffect, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Cheap],
    states: "Cheap suite runs only sensitivity.evalue; OverlapRefuter is NotApplicable on a \
        temporal-unfolded design (per-run skip surfaced as a refute.validator.not_applicable \
        diagnostic, not the support matrix's not_applicable).",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectDag,
    when: [crate::support::SupportQuery::TemporalConditionalPulse, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Frequentist],
    states: "Same one-modifier marginal pulse as the explicit TemporalDag cell, on an accepted \
        TemporalDag.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectDag,
    when: [crate::support::SupportQuery::TemporalConditionalPulse, crate::support::SupportStructure::Explicit, crate::support::SupportInference::Frequentist],
    states: "One-modifier marginal pulse on an explicit TemporalDag: (beta_T + beta_TxW * \
        mean(W)) * (active - control) on the unfolded temporal backdoor rows.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectDag,
    when: [crate::support::SupportQuery::TemporalConditionalSustained, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Frequentist],
    states: "Same single-step conditional sustained effect as the explicit cell, on an accepted \
        TemporalDag.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectDag,
    when: [crate::support::SupportQuery::TemporalConditionalSustained, crate::support::SupportStructure::Explicit, crate::support::SupportInference::Frequentist],
    states: "One-modifier marginal effect of a single-step sustained intervention on an explicit \
        TemporalDag.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalMediationAdmg,
    states: "Natural mediation of one treatment on one outcome at the pulse period through the \
        declared mediator, on a supplied or accepted TemporalAdmg, finite-discrete series: the \
        path-specific identifier decides the total, natural direct and pure natural indirect \
        effects on the unrolled window ADMG (the edge g-formula, or the district formula with the \
        recanting-district criterion). The treatment is the pulse period's coordinate, the \
        outcome the horizon period's coordinate and the mediators the declared variable at every \
        period between them. A latent common cause of the mediator and the outcome in the same \
        period is refused as not identified. One outcome horizon per study.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalMediationAdmg,
    when: [crate::support::SupportInference::Frequentist],
    states: "Frequentist: the identified functional is evaluated by the finite-discrete plug-in \
        on the lag-aligned window table, with circular blocks of consecutive windows (never \
        shorter than the window) for uncertainty when replicates are requested.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalMediationAdmg,
    when: [crate::support::SupportValidation::Cheap],
    states: "Validation cheap: Cheap and full validation run the mediation-native suite on the \
        window table.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalMediationAdmg,
    when: [crate::support::SupportValidation::Full],
    states: "Validation full: Cheap and full validation run the mediation-native suite on the \
        window table.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalMediationCpdag,
    when: [crate::support::SupportInference::Bayesian],
    states: "Per completion × horizon: existing TemporalMediationIdentifier + Bayesian mediation \
        compose. Per-horizon identified sets, each completion adjusting its own S(h) = I(h) plus \
        its mediator-outcome confounders; primary scalar is non-authoritative without a \
        ClassPrior. TemporalPag mediation stays closed. cheap/full run per-completion mediation \
        refuters. Mapped mechanism-prior transfer binds per completion and cannot upgrade \
        identification or invent class probabilities.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalMediationCpdag,
    when: [crate::support::SupportInference::Frequentist],
    states: "The reported result remains a completion identified set. Completions that fit \
        different designs, an unidentified or capped completion, and several requested horizons \
        keep an unbanded identified set: per-completion iid analytic SEs are NaN. The reported \
        result remains a completion identified set, not an enumeration-weighted mean. The \
        existing linear temporal mediation identifier runs independently on every valid \
        TemporalDag completion and horizon, each completion adjusting its own S(h) = I(h) plus \
        its mediator-outcome confounders. Completion-specific effects are returned as identified \
        sets, never an enumeration-weighted mean. TemporalPag latent-confounded natural mediation \
        is not claimed.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalMediationCpdag,
    when: [crate::support::SupportStructure::Accepted, crate::support::SupportInference::Bayesian],
    states: "Accepted structure shares the explicit per-completion evaluator.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalMediationCpdag,
    when: [crate::support::SupportStructure::Accepted, crate::support::SupportInference::Frequentist],
    states: "Accepted structure shares the explicit TemporalCpdag completion identified-set \
        evaluator.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalMediationCpdag,
    when: [crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Cheap],
    states: "Cheap mediation refuters run on every identified completion and horizon against that \
        completion's point effect.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalMediationCpdag,
    when: [crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Full],
    states: "Full adds contiguous-window stability to the cheap per-completion mediation refuters.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalMediationCpdag,
    when: [crate::support::SupportStructure::Accepted, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Cheap],
    states: "Accepted TemporalCpdag cheap suite shares the explicit per-completion mediation \
        refuters.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalMediationCpdag,
    when: [crate::support::SupportStructure::Accepted, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Full],
    states: "Accepted TemporalCpdag full suite shares the explicit per-completion mediation \
        refuters.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalMediationDag,
    states: "One mediator, lag-one treatment, linear additive mechanisms without \
        treatment-mediator interaction; the mediator (M ~ T + S), outcome (Y ~ T + M + S) and \
        reduced-form (Y ~ T + S) regressions and the refuters share one adjustment set per \
        horizon, S(h) = I(h) (the T→Y back-door set) plus every parent of M and Y that is not a \
        treatment or mediator descendant, certified on the unfolded DAG as a T→M, joint (T, M)→Y \
        and T→Y back-door set; S(h) is recorded in the temporal_mediation.adjustment_sets \
        assumption and the mediation_grid slice adjustment. A horizon whose mediator-outcome \
        confounding only a treatment descendant would block is refused (NotCertified). \
        Treatment-induced intermediate covariates require a larger path model. Natural effects \
        use the explicit no-interaction alias.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalMediationDag,
    when: [crate::support::SupportInference::Bayesian],
    states: "Bayesian mode composes independent Gaussian mechanism posteriors, retaining per-draw \
        decomposition.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalMediationDag,
    when: [crate::support::SupportInference::Frequentist],
    states: "With zero replicates no SE is published. The frequentist decomposition is compared \
        with a frozen external oracle grid.",
    reference: "assurance/verification/conformance/estimate/temporal_mediation_grid",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalMediationDag,
    when: [crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Cheap],
    states: "Cheap runs placebo-mediator and RCC contrast refits plus empirical binary \
        mediator-range overlap when applicable, plus mechanism PPC.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalMediationDag,
    when: [crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Full],
    states: "Full adds contiguous-window stability and contrast prior sensitivity to the cheap \
        mediation refuters and mechanism PPC.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalMediationDag,
    when: [crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Cheap],
    states: "Cheap runs placebo-mediator and RCC contrast refits plus empirical binary \
        mediator-range overlap when applicable.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalMediationDag,
    when: [crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Full],
    states: "Full adds contiguous-window stability to the cheap mediation refuters \
        (placebo-mediator, RCC, empirical binary mediator-range overlap when applicable).",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalMediationPag,
    states: "Natural mediation of one treatment on one outcome at the pulse period through the \
        declared mediator, on a supplied or accepted TemporalPag, finite-discrete series: each \
        stationary MAG completion of the template is unfolded one template lag further back than \
        the window, marginalized onto it by the inducing-path rule and read through the ADMGs \
        that share its MAG; the contrast is reported only when every candidate identifies it, as \
        a point when the candidates yield one functional and as the identified set over the \
        distinct functionals otherwise. The treatment is the pulse period's coordinate, the \
        outcome the horizon period's coordinate and the mediators the declared variable at every \
        period between them. A treatment with only invisible edges is refused as not identified. \
        One outcome horizon per study.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalMediationPag,
    when: [crate::support::SupportInference::Frequentist],
    states: "Frequentist: the identified functional is evaluated by the finite-discrete plug-in \
        on the lag-aligned window table, with circular blocks of consecutive windows (never \
        shorter than the window) for uncertainty when replicates are requested.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalMediationPag,
    when: [crate::support::SupportValidation::Cheap],
    states: "Validation cheap: Cheap and full validation run the mediation-native suite on the \
        window table.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalMediationPag,
    when: [crate::support::SupportValidation::Full],
    states: "Validation full: Cheap and full validation run the mediation-native suite on the \
        window table.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseAdmg,
    states: "The ADMG is read as the unrolled window of its template and identified by the \
        adjustment criterion on its proper back-door graph, so a latent common cause stays in the \
        graph; the estimator is fitted on that set and is checked against the exact rational \
        least-squares structural slope of a confounded lag-one linear law (the confounded slope \
        is not what a route publishes).",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseAdmg,
    when: [crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "Bayesian studies add the prior and posterior predictive checks of the witness \
        regression and, under full, prior sensitivity.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseAdmg,
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportValidation::Cheap],
    states: "The refuter state checks support at the evaluation point (a point beyond the \
        observed series fails the check), and for an identity-scale first derivative the \
        unit-step difference of the identified levels against the published slope and the E-value \
        sensitivity of the Pulse witness.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseAdmg,
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportValidation::Full],
    states: "The refuter state checks support at the evaluation point (a point beyond the \
        observed series fails the check), and for an identity-scale first derivative the \
        unit-step difference of the identified levels against the published slope and runs the \
        E-value and nonparametric sensitivity of the Pulse witness.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseAdmg,
    when: [crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::SemiElasticity, crate::support::SupportValidation::Cheap],
    states: "The refuter state checks support at the evaluation point (a point beyond the \
        observed series fails the check) and the E-value sensitivity of the Pulse witness.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseAdmg,
    when: [crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::SemiElasticity, crate::support::SupportValidation::Full],
    states: "The refuter state checks support at the evaluation point (a point beyond the \
        observed series fails the check) and runs the E-value and nonparametric sensitivity of \
        the Pulse witness.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseClass,
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportQuery::SemiElasticity],
    states: "Local linear slope on each identified completion, using the existing temporal \
        derivative response. The published point is the completion-weighted mean of those slopes; \
        enumeration is not a posterior probability. The Bayesian point is the completion-weighted \
        mean of isotropic posterior means. Order other than one, more than one horizon and a \
        mapped coefficient prior are refused.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseClass,
    when: [crate::support::SupportQuery::InterventionResponse],
    states: "Completions and horizons are not mixed; a disagreement diagnostic reports how far \
        the completions' witness effects spread.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseClass,
    when: [crate::support::SupportQuery::ResponseCurve],
    states: "The random common cause is not applicable: the adjustment of each horizon is a \
        certified set of lagged nodes of the supplied graph, so an independent series is not a \
        node of any certified adjustment, and that is reported with this reason.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseClass,
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportQuery::SemiElasticity, crate::support::SupportInference::Bayesian],
    states: "Band: each identified completion's derivative is drawn from the tempered \
        Gaussian-likelihood slope posterior; one completion publishes its credible band (sup-t \
        simultaneous band for several coordinates), several publish the union of the completions' \
        credible intervals as an envelope band for the identified set (completion posteriors are \
        not mixed).",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseClass,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportQuery::ResponseCurve, crate::support::SupportInference::Bayesian],
    states: "A ClassPrior publishes conditional_on_identified only when every identified atom is \
        aligned and unidentified mass is zero.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseClass,
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportQuery::SemiElasticity, crate::support::SupportInference::Frequentist],
    states: "Band: one shared circular-block bootstrap of series times refits every outcome \
        regression of every identified completion and reapplies the frozen completion weights; a \
        scalar interval or pointwise band for the completion-weighted derivative, with a sup-t \
        simultaneous band for several coordinates (CircularBlockSe). Withheld when no replicates \
        are requested, the bootstrap is cancelled, or too few replicates survive.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseClass,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportQuery::ResponseCurve, crate::support::SupportInference::Frequentist],
    states: "Per horizon x completion: TemporalResponseEstimator (curves, Set/Shift/Soft) or \
        unfolded sequential g-comp (multi-step / joint Sequence, Soft multiplicative and \
        truncated_shift) on each identified completion. Supported observation pairs ride per \
        completion: curve atoms use the tuple-level outer circular-block bootstrap; a \
        multi-completion identified set withholds the class band; observation-adjusted Sequence \
        atoms refit the nuisance and every unfolded sequential mechanism on the same resampled \
        tuples.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseClass,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "Cheap and full InterventionResponse on a TemporalDag, TemporalCpdag or TemporalPag \
        run the TemporalDag Pulse-native suite on each requested horizon's own Pulse witness (the \
        unit contrast with the response's intervention as the active arm, under that completion's \
        proof and lag indexer): overlap, the placebo and sensitivity checks and, under full, the \
        subset and bootstrap checks of the dependent-series design; Bayesian studies add the \
        predictive checks and prior sensitivity of each witness.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseClass,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportValidation::Cheap],
    states: "The whole temporal executor (horizon proofs, every identified completion and the \
        class mixing, estimation) is re-run on perturbed series: support of the published curve; \
        a placebo treatment (the treatment series with its time-ordered blocks of about n^(1/3) \
        steps shuffled, which keeps the serial structure inside a block and removes every link to \
        the outcome and the adjustment lags; the refit curve must be flat).",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseClass,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "These verdicts speak to the estimator's behaviour under perturbation of the data it \
        was given and do not certify identification. ATE-shaped contrast refuters do not apply.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseClass,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportValidation::Full],
    states: "The whole temporal executor (horizon proofs, every identified completion and the \
        class mixing, estimation) is re-run on perturbed series: support of the published curve; \
        a placebo treatment (the treatment series with its time-ordered blocks of about n^(1/3) \
        steps shuffled, which keeps the serial structure inside a block and removes every link to \
        the outcome and the adjustment lags; the refit curve must be flat); under full, a \
        circular 80% window of the series (every step is kept with equal probability, so the \
        window curves are centred on the full-sample curve; every retained step keeps its true \
        predecessor except the one after the wrap) is added and the full-sample curve must be a \
        typical draw among the window curves.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseClass,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportQuery::ResponseCurve, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportInference::Frequentist],
    states: "The published object is a completion-enumeration identified set: pointwise min/max \
        over completion point surfaces, with no weighted mean and no class-level sampling band.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseClass,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportQuery::ResponseCurve, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportStructure::Accepted],
    states: "Accepted structure shares the explicit TemporalCpdag identified-set evaluator.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseClass,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportQuery::ResponseCurve, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportInference::Frequentist],
    states: "The published object is a MAG-completion identified set: pointwise min/max over \
        completion point surfaces, with no weighted mean and no class-level sampling band.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseClass,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportQuery::ResponseCurve, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportStructure::Accepted],
    states: "Accepted structure shares the explicit TemporalPag identified-set evaluator.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseClass,
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportQuery::SemiElasticity, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "Bayesian studies add the prior and posterior predictive checks of the witness \
        regression and, under full, prior sensitivity.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseClass,
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportQuery::SemiElasticity, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Bayesian],
    states: "TemporalCpdag, accepted, Bayesian.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseClass,
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportQuery::SemiElasticity, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportStructure::Explicit, crate::support::SupportInference::Bayesian],
    states: "TemporalCpdag, explicit, Bayesian.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseClass,
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportQuery::SemiElasticity, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Frequentist],
    states: "TemporalCpdag, accepted, Frequentist.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseClass,
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportQuery::SemiElasticity, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportStructure::Explicit, crate::support::SupportInference::Frequentist],
    states: "TemporalCpdag, explicit, Frequentist.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseClass,
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportQuery::SemiElasticity, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Bayesian],
    states: "TemporalPag, accepted, Bayesian.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseClass,
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportQuery::SemiElasticity, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportStructure::Explicit, crate::support::SupportInference::Bayesian],
    states: "TemporalPag, explicit, Bayesian.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseClass,
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportQuery::SemiElasticity, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Frequentist],
    states: "TemporalPag, accepted, Frequentist.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseClass,
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportQuery::SemiElasticity, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportStructure::Explicit, crate::support::SupportInference::Frequentist],
    states: "TemporalPag, explicit, Frequentist.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseDag,
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportQuery::SemiElasticity],
    states: "Local linear slope of the unfolded temporal back-door fit at one horizon. Identity, \
        log, elasticity, observed-weight average, Jacobian and directional derivatives are that \
        slope, rescaled at the requested point. Order other than one, uniform or custom \
        weighting, more than one horizon, and a mapped coefficient prior are refused.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseDag,
    when: [crate::support::SupportQuery::InterventionResponse],
    states: "Completions and horizons are not mixed; a disagreement diagnostic reports how far \
        the completions' witness effects spread. Nested Sequence remains refused.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseDag,
    when: [crate::support::SupportQuery::ResponseCurve],
    states: "The random common cause is not applicable: the adjustment of each horizon is a \
        certified set of lagged nodes of the supplied graph, so an independent series is not a \
        node of any certified adjustment, and that is reported with this reason.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseDag,
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportQuery::SemiElasticity, crate::support::SupportInference::Bayesian],
    states: "Band: equal-tailed credible interval, or a pointwise credible band with a sup-t \
        simultaneous band for several coordinates, from joint draws of every outcome regression's \
        tempered Gaussian-likelihood posterior under the isotropic slope prior.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseDag,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportInference::Bayesian],
    states: "Multi-step / joint Sequence overlays use sequential mechanism posteriors (same \
        engine as multi-step Sustained), not bayesian.gcomp.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseDag,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportQuery::ResponseCurve, crate::support::SupportInference::Bayesian],
    states: "response.temporal.bayesian with per-horizon identified designs; Gaussian additive \
        outcome regression, one treatment, AllObserved; complete observations use this backend. \
        Known linear surfaces and posterior projection checks. Pointwise credible intervals and a \
        simultaneous credible band over the grid (response.simultaneous_band.*; max-studentized \
        deviation of posterior draws; across horizons a product of independent per-horizon \
        posteriors, not a joint horizon posterior) condition on the observed covariate and \
        treatment average. Each horizon's likelihood is tempered by 1/kappa_h (a generalized \
        power posterior; kappa_h is the largest autoregressive-prewhitened (AR(1), plus a \
        BIC-selected AR(q ≤ 4)) Newey-West long-run-variance ratio of that horizon's grid-cell \
        level scores, floored at 1; support diagnostic response.temporal_bayesian.tempering), \
        because lag-aligned h-step residuals are MA(h-1) whenever the outcome or treatment is \
        persistent and serially dependent under autocorrelated innovations; heteroskedasticity \
        and mean misspecification are not corrected; no nonlinear, derivative, stochastic-policy \
        or graph-posterior response claim. The five supported non-Complete temporal observation \
        pairs instead use estimate.temporal_observed_bayes: Gaussian SEM latent-trajectory Gibbs \
        under declared ignorable joint-trajectory CAR and distinct priors, with pointwise \
        posterior bands and a joint-draw simultaneous credible band.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseDag,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportInference::Bayesian],
    states: "Not a matrix axis.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseDag,
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportQuery::SemiElasticity, crate::support::SupportInference::Frequentist],
    states: "Band: one shared circular-block bootstrap of series times (the dependent-series \
        design; each design row keeps its lag window) refits every outcome regression of the \
        derivative on each replicate; a scalar interval, or a pointwise band with a sup-t \
        simultaneous band from the same joint replicates for several coordinates, with the \
        circular fixed-b and Bartlett kernel-bias factors (CircularBlockSe). Withheld when no \
        replicates are requested, the bootstrap is cancelled, or too few replicates survive.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseDag,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportInference::Frequentist],
    states: "The selected-AIPW outcome nuisance conditions on the declared observation set and on \
        every downstream design column (each horizon's lag-aligned treatment and adjustment \
        columns; the outcome mechanism's parents for Sequence overlays), so the pseudo-outcome \
        regression is orthogonal to the estimated selection probability; with the declared set \
        alone the nuisance omitted the second treatment lag and the iid Selected Sequence band \
        over-covered. Joint single-time Sequence is supported when every coordinate is \
        identified. Soft multiplicative scales the structural assignment. Soft truncated_shift \
        defines the population-mean-targeting shift f_policy=f+clip(mu+delta,l,u)-mu, mu=E[f] \
        under preceding interventions, preserving parent effects and innovations; outcomes are \
        not clipped.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseDag,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportQuery::ResponseCurve, crate::support::SupportInference::Frequentist],
    states: "TemporalResponseSpec is required. Unsupported non-Complete pairs refuse at compile. \
        Uncertainty: with bootstrap replicates (Study default 199) pointwise SEs come from a \
        joint circular-block bootstrap of lag-aligned rows (block max(max(unfolded span, \
        ceil(sqrt(n))), min(ceil(b_PW·n^(1/6)), n/3)), b_PW the largest Politis-White length over \
        the level's estimating scores (normal-equation scores and centered covariate columns), \
        recorded as response.temporal.block_length; every horizon refit on the same resampled \
        calendar times over their common window, covariate averages recomputed per replicate, \
        deviations scaled by the circular-Bartlett fixed-b critical-value ratio for b = \
        block/rows and the HC1 factor, and by each cell's kernel-bias factor 1/sqrt(f) \
        (response.temporal.kernel_bias_factor), f the share of the long-run variance of the \
        autoregression fitted to that cell's influence (Kendall AR(1), or the BIC-selected \
        AR(q<=4) when larger) that the block's Bartlett kernel keeps; \
        response.temporal.effective_rows carries each cell's effective rows and \
        response.temporal.block.short_series warns below 15); the pointwise band is mean +/- 1.96 \
        SE for the population level E[Y_h | do(A)], and a simultaneous band over the whole dose x \
        horizon grid (max-studentized deviation, at least 40 replicates) is published next to it \
        as support diagnostics response.simultaneous_band.{lower,upper,critical}. With zero \
        replicates no band is published (estimate.temporal_response.no_band_method): the analytic \
        homoskedastic band would treat lag-aligned rows as independent. Observation-adjusted \
        curves and single Set/Shift responses: the outer circular-block bootstrap resamples \
        lag-aligned outcome-time tuples, refits the observation nuisance and every horizon, and \
        publishes pointwise (mean +/- 1.96 SE of the same fixed-b-scaled replicates) and \
        simultaneous bands. A declared feedback mechanism (Pulse or single-step Sustained) \
        publishes the finite-horizon rollout of the declared dynamics, \
        model.delayed_feedback.finite_horizon, in place of the fitted surface; the dynamics are \
        declared, not fitted, and no band is published for them.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseDag,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportInference::Frequentist],
    states: "IndependentGiven(Z) lag-aligns Z at the policy treatment offset. Bayesian \
        observation uses its own Gaussian observed-data likelihood route, not IPCW.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseDag,
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportQuery::SemiElasticity, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "The state checks support at the evaluation point (a point beyond the observed series \
        fails the check), and for an identity-scale first derivative the unit-step difference of \
        the identified levels (the Pulse witness effect) against the published slope and runs the \
        TemporalDag Pulse-native suite on the Pulse witness at that horizon (treatment placebo \
        and data subset; full adds, under Frequentist inference, the circular-block bootstrap \
        stability).",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseDag,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "Cheap and full InterventionResponse on a TemporalDag, TemporalCpdag or TemporalPag \
        run the TemporalDag Pulse-native suite on each requested horizon's own Pulse witness (the \
        unit contrast with the response's intervention as the active arm, under that completion's \
        proof and lag indexer): overlap, the placebo and sensitivity checks and, under full, the \
        subset and bootstrap checks of the dependent-series design; Bayesian studies add the \
        predictive checks and prior sensitivity of each witness.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseDag,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportValidation::Cheap],
    states: "The whole temporal executor (horizon proofs, estimation) is re-run on perturbed \
        series: support of the published curve; a placebo treatment (the treatment series with \
        its time-ordered blocks of about n^(1/3) steps shuffled, which keeps the serial structure \
        inside a block and removes every link to the outcome and the adjustment lags; the refit \
        curve must be flat).",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseDag,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "These verdicts speak to the estimator's behaviour under perturbation of the data it \
        was given and do not certify identification. ATE-shaped contrast refuters do not apply.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseDag,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportValidation::Full],
    states: "The whole temporal executor (horizon proofs, estimation) is re-run on perturbed \
        series: support of the published curve; a placebo treatment (the treatment series with \
        its time-ordered blocks of about n^(1/3) steps shuffled, which keeps the serial structure \
        inside a block and removes every link to the outcome and the adjustment lags; the refit \
        curve must be flat); under full, a circular 80% window of the series (every step is kept \
        with equal probability, so the window curves are centred on the full-sample curve; every \
        retained step keeps its true predecessor except the one after the wrap) is added and the \
        full-sample curve must be a typical draw among the window curves.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseDag,
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportQuery::SemiElasticity, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "Bayesian studies add the prior and posterior predictive checks of the witness \
        regression and, under full, prior sensitivity.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseDag,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Frequentist],
    states: "The accepted-structure axis shares the explicit TemporalDag estimator, including \
        multi-step and joint Sequence overlays on unfolded sequential g-comp (identifier \
        temporal.backdoor.unfolded).",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalResponseDag,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Frequentist],
    states: "The accepted-structure axis runs the same temporal backdoor and g-computation path \
        as explicit TemporalDag.",
}
